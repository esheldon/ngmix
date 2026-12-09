"""
Tests for the noise-power sandwich covariance available through
Fitter(..., use_noise_image=True).

The closure tests fit an exp model to many noise realizations and
compare the empirical scatter of the recovered flux to the
reported errors via pulls:

  white noise      the sandwich must agree with the standard LM
                   errors, and both must pull at 1
  correlated noise (white noise convolved with a small kernel,
                   weight map set to the true pixel variance so
                   chi^2/dof is 1 and the standard errors do not
                   adapt) the standard errors understate the flux
                   variance; the sandwich must pull at 1
"""
import numpy as np
import pytest

import ngmix


PIXEL_SCALE = 0.2
PSF_FWHM = 0.8
DIM = 49
PSF_DIM = 33
HLR = 0.5
FLUX = 1000.0
TGUESS = 0.36


def _smooth(im, kernel):
    from scipy.signal import fftconvolve
    return fftconvolve(im, kernel, mode='same')


def _make_obs(rng, sigma, kernel=None, nband=1, with_noise=True,
              truth='exp'):
    import galsim

    psf = galsim.Gaussian(fwhm=PSF_FWHM)
    psf_im = psf.drawImage(
        nx=PSF_DIM, ny=PSF_DIM, scale=PIXEL_SCALE,
    ).array
    psf_cen = (PSF_DIM - 1) / 2
    psf_jac = ngmix.DiagonalJacobian(
        scale=PIXEL_SCALE, row=psf_cen, col=psf_cen,
    )

    if truth == 'exp':
        gal0 = galsim.Exponential(half_light_radius=HLR, flux=FLUX)
    else:
        gal0 = galsim.DeVaucouleurs(half_light_radius=HLR, flux=FLUX)
    gal = galsim.Convolve(gal0, psf)
    im0 = gal.drawImage(
        nx=DIM, ny=DIM, scale=PIXEL_SCALE,
    ).array
    cen = (DIM - 1) / 2
    jac = ngmix.DiagonalJacobian(
        scale=PIXEL_SCALE, row=cen, col=cen,
    )

    # fit the psf for the gmix used in convolution
    psf_obs = ngmix.Observation(
        psf_im.copy(),
        weight=np.ones_like(psf_im) * 1.0e12,
        jacobian=psf_jac,
    )
    am = ngmix.admom.AdmomFitter(rng=rng)
    pres = am.go(psf_obs, guess=0.1)
    psf_obs.set_gmix(pres.get_gmix())

    mbobs = ngmix.MultiBandObsList()
    for _ in range(nband):
        nz = rng.normal(scale=sigma, size=im0.shape)
        nz_extra = rng.normal(scale=sigma, size=im0.shape)
        if kernel is not None:
            nz = _smooth(nz, kernel)
            nz_extra = _smooth(nz_extra, kernel)
            pixvar = sigma ** 2 * np.sum(kernel ** 2)
        else:
            pixvar = sigma ** 2

        kw = {}
        if with_noise:
            kw['noise'] = nz_extra
        obs = ngmix.Observation(
            im0 + nz,
            weight=np.full(im0.shape, 1.0 / pixvar),
            jacobian=jac,
            psf=psf_obs.copy(),
            **kw
        )
        obslist = ngmix.ObsList()
        obslist.append(obs)
        mbobs.append(obslist)
    return mbobs


def _get_prior(rng):
    return ngmix.joint_prior.PriorSimpleSep(
        cen_prior=ngmix.priors.CenPrior(
            0.0, 0.0, PIXEL_SCALE, PIXEL_SCALE, rng=rng,
        ),
        g_prior=ngmix.priors.GPriorBA(0.3, rng=rng),
        T_prior=ngmix.priors.TwoSidedErf(
            -1.0, 0.1, 1.0e3, 1.0, rng=rng,
        ),
        F_prior=ngmix.priors.TwoSidedErf(
            -1.0e2, 1.0, 1.0e9, 1.0e8, rng=rng,
        ),
    )


def _fit_many(rng, sigma, kernel, use_noise_image, ntrial, nband=1):
    prior = _get_prior(rng)
    fitter = ngmix.fitting.Fitter(
        model='exp', prior=prior,
        use_noise_image=use_noise_image,
    )
    pulls = []
    for _ in range(ntrial):
        mbobs = _make_obs(rng, sigma, kernel=kernel, nband=nband)
        guess = np.concatenate([
            rng.uniform(-0.01, 0.01, 2),
            rng.uniform(-0.02, 0.02, 2),
            [TGUESS * rng.uniform(0.9, 1.1)],
            FLUX * rng.uniform(0.9, 1.1, nband),
        ])
        res = fitter.go(obs=mbobs, guess=guess)
        if res['flags'] != 0:
            continue
        flux = np.atleast_1d(res['flux'])
        flux_err = np.atleast_1d(res['flux_err'])
        pulls.append((flux - FLUX) / flux_err)
    return np.array(pulls)


def test_noise_cov_white_closure():
    """on white noise the sandwich must agree with the standard
    LM errors and pull at 1"""
    rng = np.random.RandomState(11)
    sigma = 8.0

    pulls_std = _fit_many(
        rng, sigma, kernel=None, use_noise_image=False, ntrial=100,
    )
    pulls_sand = _fit_many(
        rng, sigma, kernel=None, use_noise_image=True, ntrial=100,
    )
    assert abs(pulls_std.std() - 1) < 0.2
    assert abs(pulls_sand.std() - 1) < 0.2


def test_noise_cov_correlated_closure():
    """on correlated noise with an honest pixel-variance weight
    map the standard errors understate the flux variance; the
    sandwich must restore pulls of 1"""
    rng = np.random.RandomState(31)
    sigma = 8.0
    kernel = np.ones((3, 3)) / 9

    pulls_std = _fit_many(
        rng, sigma, kernel=kernel, use_noise_image=False,
        ntrial=100,
    )
    pulls_sand = _fit_many(
        rng, sigma, kernel=kernel, use_noise_image=True,
        ntrial=100,
    )
    # positively correlated noise inflates the flux variance well
    # beyond the white expectation
    assert pulls_std.std() > 1.5
    assert abs(pulls_sand.std() - 1) < 0.2


def test_noise_cov_multiband():
    """multi-band fits get per-band sandwich flux errors"""
    rng = np.random.RandomState(51)
    sigma = 8.0
    kernel = np.ones((3, 3)) / 9

    pulls = _fit_many(
        rng, sigma, kernel=kernel, use_noise_image=True,
        ntrial=50, nband=3,
    )
    assert pulls.shape[1] == 3
    for band in range(3):
        assert abs(pulls[:, band].std() - 1) < 0.25


def test_noise_cov_boundary_flags():
    """a solution at the parameter-space boundary makes the
    derivative model unevaluable (the gmix construction guards
    |g| near 1, for the analytic path and the stepped one
    alike); the sandwich must set the covariance flags, not
    raise"""
    from ngmix.fitting.noise_cov import apply_noise_cov

    rng = np.random.RandomState(91)
    mbobs = _make_obs(rng, 8.0)
    prior = _get_prior(rng)
    fitter = ngmix.fitting.Fitter(model='exp', prior=prior)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX])
    res = fitter.go(obs=mbobs, guess=guess)
    assert res['flags'] == 0

    res['pars'][2] = 1.0 - 5.0e-5
    apply_noise_cov(fit_model=res, result=res)
    assert res['flags'] != 0
    assert 'bad noise covariance' in res['errmsg']


@pytest.mark.parametrize('model', ['gauss', 'exp', 'dev'])
def test_noise_cov_analytic_vs_fd(model):
    """the analytic derivative images agree with the central
    differences away from the boundary, both image by image and
    through the assembled sandwich covariance"""
    from ngmix.fitting import noise_cov
    from ngmix.fitting.noise_cov import (
        calc_noise_cov, _dmodel_images,
    )

    rng = np.random.RandomState(55)
    mbobs = _make_obs(rng, 4.0, nband=2)
    prior = _get_prior(rng)
    fitter = ngmix.fitting.Fitter(model=model, prior=prior)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX, FLUX])
    fit_model = fitter.go(obs=mbobs, guess=guess)
    assert fit_model['flags'] == 0
    pars = fit_model['pars']
    npars = pars.size
    nshape = npars - 2

    for band in range(2):
        kpars = list(range(nshape)) + [nshape + band]
        for obs in fit_model.obs[band]:
            ana = _dmodel_images(
                fit_model=fit_model, pars=pars, band=band,
                obs=obs, kpars=kpars,
            )
            ref = _dmodel_images(
                fit_model=fit_model, pars=pars, band=band,
                obs=obs, kpars=kpars, force_fd=True,
            )
            # close but not identical: bitwise equality
            # would mean the analytic branch silently fell
            # back to the finite differences
            assert not np.array_equal(ana[0], ref[0])
            # the apodized truncation and smooth fexp make the
            # model C2 in the parameters everywhere, so every
            # pixel is compared, including the former clip
            # boundary.  The remaining differences are the fexp
            # derivative approximation (~3e-5 relative) and the
            # fd truncation error
            for a, r in zip(ana, ref):
                scale = np.abs(r).max()
                assert np.allclose(
                    a, r, atol=1.0e-4 * scale,
                )

    cov = calc_noise_cov(
        fit_model=fit_model, pars=pars,
        pars_cov0=fit_model['pars_cov0'],
    )
    saved = noise_cov.SIMPLE_ANALYTIC_MODELS
    noise_cov.SIMPLE_ANALYTIC_MODELS = ()
    try:
        ref = calc_noise_cov(
            fit_model=fit_model, pars=pars,
            pars_cov0=fit_model['pars_cov0'],
        )
    finally:
        noise_cov.SIMPLE_ANALYTIC_MODELS = saved
    assert np.allclose(
        np.sqrt(np.diag(cov)), np.sqrt(np.diag(ref)),
        rtol=5.0e-5,
    )
    # off-diagonal deviations measured against the error scale:
    # elementwise relative tolerances blow up on the near-zero
    # correlation elements
    escale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
    assert np.all(np.abs(cov - ref) < 1.0e-4 * escale)


def test_noise_cov_requires_noise():
    """use_noise_image without an attached noise image raises"""
    rng = np.random.RandomState(71)
    mbobs = _make_obs(rng, 8.0, with_noise=False)
    fitter = ngmix.fitting.Fitter(
        model='exp', use_noise_image=True,
    )
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX])
    with pytest.raises(ValueError):
        fitter.go(obs=mbobs, guess=guess)


def _objective(fit_model, pars):
    return 0.5 * np.sum(fit_model.calc_fdiff(pars) ** 2)


def _fd_hessian(fit_model, pars):
    """second differences of the fit objective"""
    from ngmix.fitting.results import get_step

    npars = pars.size
    steps = [
        get_step(pars=pars, ipar=i, nband=fit_model.nband)
        for i in range(npars)
    ]

    def func(shifts):
        p = pars.copy()
        for i, sign in shifts:
            p[i] += sign * steps[i]
        return _objective(fit_model, p)

    f0 = func(())
    hess = np.zeros((npars, npars))
    for a in range(npars):
        hess[a, a] = (
            func(((a, 1),)) - 2 * f0 + func(((a, -1),))
        ) / steps[a] ** 2
        for b in range(a + 1, npars):
            hess[a, b] = hess[b, a] = (
                func(((a, 1), (b, 1))) - func(((a, 1), (b, -1)))
                - func(((a, -1), (b, 1))) + func(((a, -1), (b, -1)))
            ) / (4 * steps[a] * steps[b])
    return hess


@pytest.mark.parametrize('with_prior', [False, True])
@pytest.mark.parametrize('model', ['gauss', 'exp', 'dev'])
def test_full_errors_hessian_vs_fd(model, with_prior):
    """the full curvature agrees with second differences of the
    objective, for a mismatched model where the residual dependent
    part is large, and differs from the Gauss-Newton curvature"""
    from ngmix.fitting.noise_cov import calc_hessian

    rng = np.random.RandomState(8)
    truth = 'exp' if model == 'dev' else 'dev'
    mbobs = _make_obs(rng, 0.5, nband=2, truth=truth)
    prior = _get_prior(rng) if with_prior else None
    fitter = ngmix.fitting.Fitter(model=model, prior=prior)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX, FLUX])
    fit_model = fitter.go(obs=mbobs, guess=guess)
    assert fit_model['flags'] == 0
    pars = fit_model['pars']

    hess = calc_hessian(fit_model=fit_model, pars=pars)
    ref = _fd_hessian(fit_model, pars)
    assert np.allclose(hess, hess.T)

    scale = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
    assert np.all(np.abs(hess - ref) < 1.0e-3 * scale)

    # the Gauss-Newton curvature is not the full curvature here
    gn = np.linalg.inv(fit_model['pars_cov0'])
    assert np.any(np.abs(gn - ref) > 1.0e-2 * scale)


def test_full_errors_matched():
    """for a matched model at high signal to noise the residual
    dependent curvature is small and the full errors agree with the
    Gauss-Newton errors"""
    rng = np.random.RandomState(18)
    mbobs = _make_obs(rng, 0.5)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX])

    res = ngmix.fitting.Fitter(model='exp').go(obs=mbobs, guess=guess)
    fres = ngmix.fitting.Fitter(
        model='exp', full_errors=True,
    ).go(obs=mbobs, guess=guess)
    assert res['flags'] == 0 and fres['flags'] == 0
    assert np.allclose(res['pars'], fres['pars'])

    err0 = np.sqrt(np.diag(res['pars_cov0']))
    assert np.allclose(fres['pars_err'], err0, rtol=0.02)
    assert not np.array_equal(fres['pars_err'], err0)
    assert np.allclose(fres['pars_cov0'], res['pars_cov0'])


def test_full_errors_validation():
    """full_errors requires a model with an analytic jacobian, and
    the weight map noise requires the full curvature"""
    from ngmix.fitting.noise_cov import apply_noise_cov

    with pytest.raises(ValueError):
        ngmix.fitting.Fitter(model='bd', full_errors=True)
    for model in ('gauss', 'exp', 'dev'):
        ngmix.fitting.Fitter(model=model, full_errors=True)

    with pytest.raises(ValueError):
        apply_noise_cov(
            fit_model=None, result={}, full_errors=False,
            use_noise_image=False,
        )


def test_full_errors_not_minimum_flags():
    """away from a minimum, where the curvature is not positive
    definite, and at the parameter boundary, the covariance flags
    are set"""
    from ngmix.fitting.noise_cov import apply_noise_cov, calc_hessian

    rng = np.random.RandomState(28)
    mbobs = _make_obs(rng, 0.5)
    fitter = ngmix.fitting.Fitter(model='exp', full_errors=True)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX])
    res = fitter.go(obs=mbobs, guess=guess)
    assert res['flags'] == 0

    # far too large: the objective is concave in T there
    pars = res['pars'].copy()
    pars[4] *= 20
    hess = calc_hessian(fit_model=res, pars=pars)
    assert np.linalg.eigvalsh(hess)[0] < 0

    saved = res['pars'].copy()
    res['pars'][:] = pars
    apply_noise_cov(
        fit_model=res, result=res, full_errors=True,
        use_noise_image=False,
    )
    assert res['flags'] != 0
    assert 'bad noise covariance' in res['errmsg']

    res['flags'] = 0
    res['pars'][:] = saved
    res['pars'][2] = 1.0 - 5.0e-5
    apply_noise_cov(
        fit_model=res, result=res, full_errors=True,
        use_noise_image=False,
    )
    assert res['flags'] != 0


def _scatter_ratios(rng, sigma, kernel, ntrial, **kw):
    """
    fit a gaussian to a de Vaucouleurs profile, and return the
    scatter of T and the flux over the rms of their reported errors
    """
    fitter = ngmix.fitting.Fitter(model='gauss', **kw)
    pars, errs = [], []
    for _ in range(ntrial):
        mbobs = _make_obs(rng, sigma, kernel=kernel, truth='dev')
        guess = np.concatenate([
            rng.uniform(-0.01, 0.01, 2),
            rng.uniform(-0.02, 0.02, 2),
            [TGUESS * rng.uniform(0.9, 1.1)],
            [FLUX * rng.uniform(0.9, 1.1)],
        ])
        res = fitter.go(obs=mbobs, guess=guess)
        assert res['flags'] == 0
        pars.append(res['pars'][4:6])
        errs.append(res['pars_err'][4:6])
    pars = np.array(pars)
    errs = np.array(errs)
    return pars.std(axis=0) / np.sqrt((errs ** 2).mean(axis=0))


def test_full_errors_mismatch_mc():
    """under model mismatch on white noise the standard errors
    understate the scatter of the size and flux; the full errors
    are calibrated"""
    ntrial = 300
    std = _scatter_ratios(
        np.random.RandomState(38), 1.0, None, ntrial,
    )
    full = _scatter_ratios(
        np.random.RandomState(38), 1.0, None, ntrial,
        full_errors=True,
    )
    # measured with 4000 trials: 1.24 and 1.11 for T and flux
    assert std[0] > 1.1
    assert np.all(np.abs(full - 1) < 0.12)


def test_full_errors_mismatch_noise_image_mc():
    """under model mismatch on correlated noise the noise image
    sandwich with the Gauss-Newton curvature understates the
    scatter of the size; with the full curvature it is calibrated"""
    ntrial = 300
    kernel = np.ones((3, 3)) / 9
    gn = _scatter_ratios(
        np.random.RandomState(48), 3.0, kernel, ntrial,
        use_noise_image=True,
    )
    full = _scatter_ratios(
        np.random.RandomState(48), 3.0, kernel, ntrial,
        use_noise_image=True, full_errors=True,
    )
    # measured with 4000 trials: 1.29 and 1.14 for T and flux
    assert gn[0] > 1.1
    assert np.all(np.abs(full - 1) < 0.15)


def _boxcar_autocov(sigma):
    """the autocovariance of white noise of scale sigma averaged
    over a 3x3 boxcar, at lags -2..2"""
    tri = np.array([1.0, 2.0, 3.0, 2.0, 1.0]) / 9.0
    return np.outer(tri, tri) * sigma ** 2


def test_noise_autocov_B_empirical():
    """the middle factor from the known autocovariance agrees with
    the covariance of the kernel sums over many noise realizations,
    as does the average of that from the noise images"""
    from ngmix.fitting.noise_cov import calc_noise_B, _dmodel_images

    rng = np.random.RandomState(58)
    sigma = 3.0
    kernel = np.ones((3, 3)) / 9
    mbobs = _make_obs(rng, sigma, kernel=kernel)
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX])
    fit_model = ngmix.fitting.Fitter(model='exp').go(
        obs=mbobs, guess=guess,
    )
    assert fit_model['flags'] == 0
    pars = fit_model['pars']

    acov = _boxcar_autocov(sigma)
    B = calc_noise_B(
        fit_model=fit_model, pars=pars, noise_autocovs=[acov],
    )
    assert np.allclose(B, B.T)

    kpars = [0, 1, 2, 3, 4, 5]
    obs = fit_model.obs[0][0]
    hs = np.array([
        obs.weight * dim for dim in _dmodel_images(
            fit_model=fit_model, pars=pars, band=0, obs=obs,
            kpars=kpars,
        )
    ])
    ntrial = 4000
    dims = obs.image.shape
    sums = np.zeros((ntrial, len(kpars)))
    for i in range(ntrial):
        # drawn larger and trimmed, so the edges are not smoothed
        # against zeros
        nz = _smooth(
            rng.normal(scale=sigma, size=(dims[0] + 4, dims[1] + 4)),
            kernel,
        )[2:-2, 2:-2]
        sums[i] = (hs * nz).sum(axis=(1, 2))
    emp = np.cov(sums.T)

    scale = np.sqrt(np.outer(np.diag(emp), np.diag(emp)))
    assert np.all(np.abs(B - emp) < 0.07 * scale)

    # the pair count normalization keeps the noise image estimate
    # unbiased on the stamp; the plain periodogram is 3% low here
    nimage = 400
    Bmean = np.zeros(B.shape)
    for _ in range(nimage):
        obs.noise = _smooth(
            rng.normal(scale=sigma, size=(dims[0] + 4, dims[1] + 4)),
            kernel,
        )[2:-2, 2:-2]
        Bmean += calc_noise_B(fit_model=fit_model, pars=pars)
    Bmean /= nimage
    assert np.all(np.abs(Bmean - B) < 0.02 * scale)

    with pytest.raises(ValueError):
        calc_noise_B(
            fit_model=fit_model, pars=pars,
            noise_autocovs=[acov, acov],
        )


def test_noise_autocov_keyword():
    """noise_autocov needs no noise image, takes one array for every
    band or one per band, and replaces the errors but not the fit"""
    rng = np.random.RandomState(68)
    sigma = 3.0
    kernel = np.ones((3, 3)) / 9
    mbobs = _make_obs(
        rng, sigma, kernel=kernel, nband=2, with_noise=False,
    )
    guess = np.array([0.0, 0.0, 0.0, 0.0, TGUESS, FLUX, FLUX])
    acov = _boxcar_autocov(sigma)

    std = ngmix.fitting.Fitter(model='exp').go(obs=mbobs, guess=guess)
    assert std['flags'] == 0

    results = []
    for kw in (
        {'noise_autocov': acov},
        {'noise_autocov': [acov, acov]},
        {'noise_autocov': acov, 'full_errors': True},
        # the autocovariance takes precedence over the noise image
        {'noise_autocov': acov, 'use_noise_image': True},
    ):
        res = ngmix.fitting.Fitter(model='exp', **kw).go(
            obs=mbobs, guess=guess,
        )
        assert res['flags'] == 0
        assert np.allclose(res['pars'], std['pars'])
        # the standard errors are far too small on this noise
        assert np.all(res['pars_err'] > 2 * std['pars_err'])
        results.append(res)

    assert np.array_equal(results[0]['pars_cov'], results[1]['pars_cov'])
    assert np.array_equal(results[0]['pars_cov'], results[3]['pars_cov'])
    # a matched model: the two curvatures nearly agree
    assert np.allclose(
        results[0]['pars_err'], results[2]['pars_err'], rtol=0.1,
    )

    with pytest.raises(ValueError):
        ngmix.fitting.Fitter(
            model='exp', noise_autocov=[acov, acov, acov],
        ).go(obs=mbobs, guess=guess)


def test_noise_autocov_mismatch_mc():
    """under model mismatch on correlated noise the errors with the
    full curvature and the known autocovariance are calibrated, and
    the flux error scatters less from trial to trial than that from
    the noise image of the stamp.  The scatter of the size error is
    mostly that of the fit itself"""
    ntrial = 300
    sigma = 3.0
    kernel = np.ones((3, 3)) / 9
    acov = _boxcar_autocov(sigma)

    def run(**kw):
        rng = np.random.RandomState(78)
        fitter = ngmix.fitting.Fitter(
            model='gauss', full_errors=True, **kw
        )
        pars, errs = [], []
        for _ in range(ntrial):
            mbobs = _make_obs(rng, sigma, kernel=kernel, truth='dev')
            guess = np.concatenate([
                rng.uniform(-0.01, 0.01, 2),
                rng.uniform(-0.02, 0.02, 2),
                [TGUESS * rng.uniform(0.9, 1.1)],
                [FLUX * rng.uniform(0.9, 1.1)],
            ])
            res = fitter.go(obs=mbobs, guess=guess)
            assert res['flags'] == 0
            pars.append(res['pars'][4:6])
            errs.append(res['pars_err'][4:6])
        return np.array(pars), np.array(errs)

    pars, errs = run(noise_autocov=acov)
    ipars, ierrs = run(use_noise_image=True)
    assert np.array_equal(pars, ipars)

    ratio = pars.std(axis=0) / np.sqrt((errs ** 2).mean(axis=0))
    assert np.all(np.abs(ratio - 1) < 0.12)

    scat = errs.std(axis=0) / errs.mean(axis=0)
    iscat = ierrs.std(axis=0) / ierrs.mean(axis=0)
    # measured: 0.065 and 0.138 for the flux
    assert scat[1] < 0.7 * iscat[1]
    assert scat[0] < iscat[0]
