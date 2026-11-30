"""
Sandwich covariance for LM fits under stationary correlated noise,
using the per-mode noise power measured from noise images attached
to the observations, in the same spirit as use_noise_image for the
pre-psf moment fitters.

The LM machinery reports pars_cov0 * chi2/dof, which only adapts to
the overall pixel variance.  Under stationary correlated noise the
covariance of the weighted least squares estimator is the sandwich

    Cov = A^-1 B A^-1

where A^-1 = pars_cov0 is the curvature at the solution (including
any prior curvature, which shapes the estimator's response) and

    B_ab = sum_epochs sum_pq g_a(p) C(p - q) g_b(q)

with g_a = weight * dmodel/dp_a the influence kernel of parameter a
and C the noise autocovariance, estimated from the epoch's noise
image: at each lag the average of the products over the pairs of
good pixels (see ngmix.prepsfadmom.full_errors.sums_cov_noise).
Normalizing by the number of pairs keeps the estimate unbiased on a
small stamp, where the plain periodogram of the noise image loses
the pairs that wrap around the edges.  For white noise at the
weight-map level B reduces to the data block of A and the sandwich
returns pars_cov0.

The noise image attached to each observation must be an independent
realization of the noise, in the same frame as the image.

pars_cov0 is the Gauss-Newton curvature (J^T J)^-1, with J the
jacobian of the fdiff vector f.  It leaves out the part of the
curvature of the objective sum(f^2)/2 that depends on the residuals

    H = J^T J + sum_i f_i d^2 f_i / dp dp

That part averages to zero when the model family contains the
truth, but not under model mismatch, where the residuals have a
systematic part.  With full_errors the outer factors of the sandwich
are H^-1 rather than pars_cov0, the response of the solution to the
data evaluated at the observed data rather than at the converged
model.  B is then taken from the noise image when one is used, or
from the weight map (the data block of J^T J) otherwise.

The autocovariance of a small stamp is a noisy estimate, and it is
not guaranteed to be positive semi-definite.  In Monte Carlo tests
with noise correlated over 3 pixels and an exponential model, the
reported flux error on a 32 pixel stamp scattered by 30 percent, was
less than half the right value in 3 percent of fits, and in 0.2
percent the covariance was not positive definite, which sets the
covariance flags.  At 24 pixels these were 7 and 3 percent.  At 48
pixels 0.1 percent were below half with none flagged, and at 64
pixels none were (scatter 19 percent at 48 pixels, 15 at 64 and 9 at
128).  The plain periodogram
is positive semi-definite with a lighter tail (0.8 percent below
half), but is biased low, by 8 percent in the median flux error on
that stamp against 5 percent.

For stamps smaller than about 48 pixels use a noise autocovariance
instead.  When a noise
autocovariance is sent, measured on a larger region with the same
noise (ngmix.prepsfadmom.full_errors.noise_autocov), B is formed
from that C instead, and the noise images are not used.
"""
__all__ = [
    'calc_noise_cov', 'calc_noise_B', 'calc_hessian', 'apply_noise_cov',
]

import numpy as np

from .. import gmix
from ..gexceptions import GMixRangeError
from .leastsqbound import _test_cov, _get_def_stuff
from .results import (
    SIMPLE_ANALYTIC_MODELS, get_model_deriv_data, get_step,
)


def apply_noise_cov(fit_model, result, full_errors=False,
                    use_noise_image=True, noise_autocovs=None):
    """
    Replace the chi^2-scaled LM covariance in the result with the
    sandwich covariance.  No-op unless the fit succeeded and the
    curvature is usable.  On a bad sandwich covariance the
    covariance test flags are set and the errors are set to the
    defaults, as in run_leastsq.

    Parameters
    ----------
    fit_model: FitModel
        The fit model holding the observations, model and band
        parameter mapping
    result: dict
        The result dict from run_leastsq, modified in place
    full_errors: bool, optional
        If True, the outer factors of the sandwich are the inverse
        of the full curvature of the objective at the solution,
        including the residual dependent part, rather than the
        Gauss-Newton pars_cov0.  Only available for the models
        with an analytic jacobian.  Default False.
    use_noise_image: bool, optional
        If True, the default, the middle factor is accumulated
        from the noise power of the noise images attached to the
        observations.  If False it is taken from the weight map,
        for white noise; this requires full_errors=True, since
        with the Gauss-Newton curvature that sandwich is just
        pars_cov0.
    noise_autocovs: sequence of arrays, optional
        The noise autocovariance of each band, as lag arrays from
        ngmix.prepsfadmom.full_errors.noise_autocov.  When sent
        the middle factor is formed from these, and neither the
        noise images nor the level of the weight map are used.
    """
    if (not full_errors and not use_noise_image
            and noise_autocovs is None):
        raise ValueError(
            'use_noise_image=False requires full_errors=True '
            'or noise_autocovs'
        )

    if result['flags'] != 0:
        return

    pcov0 = result.get('pars_cov0')

    if pcov0 is None or not np.all(np.isfinite(pcov0)):
        return

    pars = result['pars']
    npars = pars.size

    try:
        if full_errors:
            hess, jtj = _calc_curvature(
                fit_model=fit_model, pars=pars,
            )
            ainv = _invert_hessian(hess)
        else:
            ainv = pcov0
            jtj = None

        if ainv is None:
            # the curvature is not positive definite: the
            # solution is not a minimum of the objective
            cov = np.full((npars, npars), np.nan)
        else:
            if noise_autocovs is not None or use_noise_image:
                B = calc_noise_B(
                    fit_model=fit_model, pars=pars,
                    noise_autocovs=noise_autocovs,
                )
            else:
                B = jtj
            cov = ainv @ B @ ainv
    except GMixRangeError:
        # a difference step left the valid gmix or prior domain:
        # the solution sits at a parameter boundary (T near the
        # domain edge, |g| near 1), where the sandwich is not
        # evaluable
        cov = np.full((npars, npars), np.nan)

    if not np.all(np.isfinite(cov)):
        cflags = _test_cov(np.diag(np.full(npars, -1.0)))
    else:
        cflags = _test_cov(cov)

    if cflags != 0:
        result['flags'] |= cflags
        result['errmsg'] = 'bad noise covariance matrix'
        _, result['pars_cov'], result['pars_err'] = (
            _get_def_stuff(npars)
        )
    else:
        result['pars_cov'] = cov
        result['pars_err'] = np.sqrt(np.diag(cov))


def calc_noise_cov(fit_model, pars, pars_cov0):
    """
    Calculate the sandwich covariance pars_cov0 B pars_cov0 with B
    accumulated from the per-mode noise power of every epoch's
    attached noise image.

    Parameters
    ----------
    fit_model: FitModel
        The fit model holding the observations, model and band
        parameter mapping
    pars: array
        Parameters at the solution
    pars_cov0: array
        The unscaled covariance (J^T J)^-1 from the fit

    Returns
    -------
    cov: (npars, npars) array
    """
    B = calc_noise_B(fit_model=fit_model, pars=pars)
    return pars_cov0 @ B @ pars_cov0


def calc_noise_B(fit_model, pars, noise_autocovs=None):
    """
    Calculate the middle factor of the sandwich, the covariance of
    the data dependent part of the gradient of the objective,
    accumulated from the noise autocovariance measured from every
    epoch's attached noise image, or from the noise autocovariance
    of each band when that is sent.

    Parameters
    ----------
    fit_model: FitModel
        The fit model holding the observations, model and band
        parameter mapping
    pars: array
        Parameters at the solution
    noise_autocovs: sequence of arrays, optional
        The noise autocovariance of each band, as lag arrays from
        ngmix.prepsfadmom.full_errors.noise_autocov.  Used in
        place of the noise images.  Pixels with zero weight carry
        no noise.

    Returns
    -------
    B: (npars, npars) array
    """
    npars = pars.size
    nband = fit_model.nband
    nshape = npars - nband

    # imported here: prepsfadmom imports the fitting package
    from ..prepsfadmom.full_errors import sums_cov_noise

    if noise_autocovs is not None and len(noise_autocovs) != nband:
        raise ValueError(
            'got %d noise autocovariances for %d bands' % (
                len(noise_autocovs), nband,
            )
        )

    B = np.zeros((npars, npars))
    for band in range(nband):
        kpars = list(range(nshape)) + [nshape + band]

        for obs in fit_model.obs[band]:
            dimages = _dmodel_images(
                fit_model=fit_model, pars=pars, band=band,
                obs=obs, kpars=kpars,
            )
            hs = np.array([obs.weight * dim for dim in dimages])
            if noise_autocovs is not None:
                cov = sums_cov_noise(
                    hs, weight=obs.weight,
                    autocov=noise_autocovs[band],
                )
            else:
                cov = sums_cov_noise(
                    hs, noise=obs.noise, weight=obs.weight,
                )
            B[np.ix_(kpars, kpars)] += cov

    return B


def calc_hessian(fit_model, pars):
    """
    Calculate the full curvature of the fit objective sum(f^2)/2 at
    the given parameters, with f the fdiff vector of the fit model
    (the prior rows and the pixel rows)

        H = J^T J + sum_i f_i d^2 f_i / dp dp

    The Gauss-Newton curvature of the LM fit is the first term.
    The second depends on the residuals; it averages to zero when
    the model family contains the truth but not under model
    mismatch.

    The pixel part of the second term is formed from central
    differences of the analytic jacobian, so this is only available
    for the simple models, see SIMPLE_ANALYTIC_MODELS.  The prior
    part of H is formed from second differences of the prior rows
    of the objective.

    Parameters
    ----------
    fit_model: FitModel
        The fit model holding the observations, model and prior
    pars: array
        Parameters at which to evaluate the curvature

    Returns
    -------
    hess: (npars, npars) array

    Raises
    ------
    GMixRangeError if the model or prior is not evaluable within a
    difference step of the parameters
    """
    hess, _ = _calc_curvature(fit_model=fit_model, pars=pars)
    return hess


def _calc_curvature(fit_model, pars):
    """
    the full curvature, see calc_hessian, and the Gauss-Newton
    curvature of the pixel rows alone, which is also the covariance
    of the data dependent part of the gradient for white noise at
    the weight map level

    returns hess, jtj
    """
    if fit_model.model_name not in SIMPLE_ANALYTIC_MODELS:
        raise ValueError(
            'the full curvature is not available for model '
            '%s' % fit_model.model_name
        )

    pars = np.array(pars, dtype='f8')
    npars = pars.size
    nband = fit_model.nband

    nprior = _get_nprior_rows(fit_model=fit_model, pars=pars)

    fdiff = fit_model.calc_fdiff(pars)[nprior:]

    jac = _data_jacobian(
        fit_model=fit_model, pars=pars, nprior=nprior,
    )

    jtj = jac.T @ jac

    # sum_i f_i d^2 f_i / dp_a dp_c over the pixel rows, by central
    # differences of the analytic jacobian with respect to p_c
    resid = np.zeros((npars, npars))
    p = pars.copy()

    for ipar in range(npars):
        step = get_step(pars=pars, ipar=ipar, nband=nband)
        djac = []

        for sign in (1, -1):
            p[:] = pars
            p[ipar] += sign * step
            djac.append(_data_jacobian(
                fit_model=fit_model, pars=p, nprior=nprior,
            ))
        resid[:, ipar] = (djac[0] - djac[1]).T @ fdiff / (2 * step)

    # symmetric up to the truncation error of the differences
    resid = 0.5 * (resid + resid.T)

    hess = jtj + resid

    if nprior > 0:
        hess += _prior_hessian(
            fit_model=fit_model, pars=pars, nprior=nprior,
        )

    # leave the mixture buffers of the fit model at the solution
    fit_model.calc_fdiff(pars)
    return hess, jtj


def _get_nprior_rows(fit_model, pars):
    """
    the number of fdiff rows filled by the prior, which can be
    fewer than the n_prior_pars slots; the pixel rows follow
    """
    if fit_model.prior is None:
        return 0

    tmp = np.zeros(fit_model.n_prior_pars)

    return fit_model.prior.fill_fdiff(pars, tmp)


def _data_jacobian(fit_model, pars, nprior):
    """
    the pixel rows of the analytic jacobian.  calc_jacobian reports
    parameters out of range with a zero jacobian, for the LM
    iteration; here that is an error
    """
    jac = fit_model.calc_jacobian(pars)[nprior:]

    if not np.any(jac):
        raise GMixRangeError('jacobian not evaluable')

    return jac


def _prior_objective(fit_model, pars, nprior):
    """
    the prior part of the objective, half the sum of the squared
    prior rows of the fdiff vector
    """
    tmp = np.zeros(fit_model.n_prior_pars)
    fit_model.prior.fill_fdiff(pars, tmp)
    val = 0.5 * np.sum(tmp[:nprior] ** 2)

    if not np.isfinite(val):
        raise GMixRangeError('prior not finite')

    return val


def _prior_hessian(fit_model, pars, nprior):
    """
    the curvature of the prior part of the objective by central
    second differences.  This is a smooth scalar function with none
    of the table noise of the rendered model, and cheap to evaluate
    """
    npars = pars.size
    nband = fit_model.nband

    steps = [
        get_step(pars=pars, ipar=ipar, nband=nband)
        for ipar in range(npars)
    ]

    def func(shifts):
        p = pars.copy()
        for ipar, sign in shifts:
            p[ipar] += sign * steps[ipar]
        return _prior_objective(
            fit_model=fit_model, pars=p, nprior=nprior,
        )

    f0 = func(())
    hess = np.zeros((npars, npars))

    for a in range(npars):
        hess[a, a] = (
            func(((a, 1),)) - 2 * f0 + func(((a, -1),))
        ) / steps[a] ** 2

        for b in range(a + 1, npars):
            val = (
                func(((a, 1), (b, 1))) - func(((a, 1), (b, -1)))
                - func(((a, -1), (b, 1))) + func(((a, -1), (b, -1)))
            ) / (4 * steps[a] * steps[b])
            hess[a, b] = val
            hess[b, a] = val

    return hess


def _invert_hessian(hess):
    """
    the inverse of the curvature, or None if it is not finite or
    not positive definite
    """
    if not np.all(np.isfinite(hess)):
        return None

    try:
        eigvals = np.linalg.eigvalsh(hess)
        if eigvals[0] <= 0:
            return None
        return np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        return None


def _dmodel_images(fit_model, pars, band, obs, kpars,
                   force_fd=False):
    """
    the derivative images of the convolved model for the
    given parameter indices: a single analytic pass for the
    simple models (every derivative of a rendered gaussian
    shares the render's exponential, replacing the twelve
    renders of the stepped evaluation), central differences
    otherwise
    """

    from .derivs_nb import deriv_images

    if (
        force_fd
        or fit_model.model_name not in SIMPLE_ANALYTIC_MODELS
    ):
        return [
            _dmodel(
                fit_model=fit_model, pars=pars, ipar=a,
                band=band, obs=obs,
            )
            for a in kpars
        ]

    band_pars = fit_model.get_band_pars(pars=pars, band=band)
    g1, g2, T, flux = band_pars[2:6]

    gm0 = gmix.make_gmix_model(band_pars, fit_model.model)

    if obs.has_psf_gmix():
        gmc = gm0.convolve(obs.psf.gmix)
    else:
        gmc = gm0

    gpars, dcov = get_model_deriv_data(
        gm0=gm0, gmc=gmc, g1=g1, g2=g2, T=T,
    )

    dims = obs.image.shape
    rows, cols = np.mgrid[0:dims[0], 0:dims[1]]

    vv, uu = obs.jacobian.get_vu(
        row=rows.ravel().astype('f8'),
        col=cols.ravel().astype('f8'),
    )

    out = np.zeros((6, vv.size))

    deriv_images(
        gpars, dcov, vv, uu,
        np.full(vv.size, obs.jacobian.area), out,
    )

    # out rows: value, cen1, cen2, g1, g2, T; the flux
    # derivative is the value image over the flux (the model is
    # linear in flux).  kpars is the shape parameters followed
    # by this band's flux

    images = [
        out[k].reshape(dims) for k in (1, 2, 3, 4, 5)
    ]

    if flux != 0.0:
        images.append(out[0].reshape(dims) / flux)
    else:
        images.append(_dmodel(
            fit_model=fit_model, pars=pars, ipar=kpars[-1],
            band=band, obs=obs,
        ))

    return images


def _dmodel(fit_model, pars, ipar, band, obs):
    """
    central difference derivative image of the convolved model
    with respect to one parameter
    """

    step = get_step(pars=pars, ipar=ipar, nband=fit_model.nband)

    ims = []

    for sign in (1, -1):
        p = pars.copy()
        p[ipar] += sign * step

        band_pars = fit_model.get_band_pars(pars=p, band=band)
        gm = gmix.make_gmix_model(band_pars, fit_model.model)

        if obs.has_psf_gmix():
            gm = gm.convolve(obs.psf.gmix)

        # the same fast exp and apodized truncation as the fdiff
        # renders, consistent with the fit's objective

        ims.append(gm.make_image(
            obs.image.shape, jacobian=obs.jacobian,
            fast_exp=True,
        ))

    return (ims[0] - ims[1]) / (2 * step)
