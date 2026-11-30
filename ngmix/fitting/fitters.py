"""
- todo
    - remove old unused fitters
"""
__all__ = ['Fitter', 'CoellipFitter', 'PSFFluxFitter']
import logging

import numpy as np

from .leastsqbound import run_leastsq
from .noise_cov import apply_noise_cov
from .. import gmix
from ..defaults import DEFAULT_LM_PARS
from .results import (
    FitModel, CoellipFitModel, PSFFluxFitModel,
    SIMPLE_ANALYTIC_MODELS,
)

LOGGER = logging.getLogger(__name__)


class Fitter(object):
    """
    A class for doing a fit using levenberg marquardt

    Parameters
    ----------
    model: str
        The model to fit
    prior: ngmix prior
        A prior for fitting
    fit_pars: dict
        Parameters to send to the leastsq fitting routine
    use_noise_image: bool, optional
        If True, replace the chi^2-scaled LM covariance with the
        noise-power sandwich covariance, with the per-mode noise
        power measured from the noise image attached to each
        observation (obs.noise).  Use this to get accurate
        parameter errors in the presence of stationary correlated
        noise, such as that induced by coadding or metacal.  The
        noise image must be an independent realization of the
        noise, in the same frame as the image.  The noise
        autocovariance measured from a small stamp is noisy, and
        this should not be relied on for stamps smaller than about
        48 pixels: on a 32 pixel stamp with noise correlated over
        3 pixels, a few percent of the reported flux errors were
        less than half the right value, and 0.2 percent of the fits
        had a covariance that was not positive definite and were
        flagged; at 48 pixels these were 0.1 percent and none.  For
        small stamps send noise_autocov, measured on
        a larger region with the same noise.  Default False.
    analytic_jacobian: bool, optional
        If True, the least squares fitting uses the analytic
        jacobian of the fdiff vector for the simple models
        gauss, exp and dev, rather than the finite difference
        approximation.  This is the exact derivative of the
        objective and needs far fewer function evaluations.
        Other models always use the finite differences.
        Default True.
    full_errors: bool, optional
        If True, replace the chi^2-scaled LM covariance with the
        sandwich covariance formed with the full curvature of the
        fit objective at the solution, including the part that
        depends on the residuals, rather than the Gauss-Newton
        curvature (J^T J) of the LM fit.  The two agree when the
        model describes the data, but under model mismatch the
        residuals have a systematic part and the Gauss-Newton
        errors are wrong.  The noise is taken from the weight map,
        or from the noise image if use_noise_image is also set.
        Only available for the models gauss, exp and dev.  A fit
        for which the curvature is not positive definite gets the
        covariance flags set.  Default False.
    noise_autocov: array or sequence of arrays, optional
        The noise autocovariance, as a lag array from
        ngmix.prepsfadmom.full_errors.noise_autocov: one array for
        every band, or a sequence with one per band.  When sent
        the chi^2-scaled LM covariance is replaced with the
        sandwich covariance for stationary correlated noise with
        this autocovariance, with the Gauss-Newton curvature or,
        with full_errors=True, the full curvature.  This is an
        alternative to use_noise_image, for which the noise power
        is measured from the noise image of each observation; that
        estimate is noisy for a small stamp, while the
        autocovariance can be measured on a larger region with the
        same noise.  The noise images are not used, and the weight
        maps only weight the fit.
    """

    def __init__(self, model, prior=None, fit_pars=None, use_noise_image=False,
                 analytic_jacobian=True, full_errors=False,
                 noise_autocov=None):
        self.prior = prior
        self.model = gmix.get_model_num(model)
        self.model_name = gmix.get_model_name(self.model)
        self.use_noise_image = use_noise_image
        self.analytic_jacobian = analytic_jacobian
        self.full_errors = full_errors
        self.noise_autocov = noise_autocov

        if (self.full_errors
                and self.model_name not in SIMPLE_ANALYTIC_MODELS):
            raise ValueError(
                'full_errors=True is only available for models '
                '%s, got %s' % (
                    ', '.join(SIMPLE_ANALYTIC_MODELS), self.model_name,
                )
            )

        if fit_pars is not None:
            self.fit_pars = fit_pars.copy()
        else:
            self.fit_pars = DEFAULT_LM_PARS.copy()

    def go(self, obs, guess):
        """
        Run leastsq and set the result

        Parameters
        ----------
        obs: Observation, ObsList, or MultiBandObsList
            Observation(s) to fit
        guess: array
            Array of initial parameters for the fit

        Returns
        --------
        a dict-like which contains the result as well as functions used for the
        fitting.

        """

        fit_model = self._make_fit_model(obs=obs, guess=guess)

        noise_autocovs = self._get_noise_autocovs(fit_model.nband)

        if self.use_noise_image and noise_autocovs is None:
            for obslist in fit_model.obs:
                for tobs in obslist:
                    if not tobs.has_noise():
                        raise ValueError(
                            'obs.noise must be set when '
                            'use_noise_image=True'
                        )

        if (self.analytic_jacobian
                and self.model_name in SIMPLE_ANALYTIC_MODELS):
            dfun = fit_model.calc_jacobian
        else:
            dfun = None

        result = run_leastsq(
            fit_model.calc_fdiff,
            guess=guess,
            n_prior_pars=fit_model.n_prior_pars,
            bounds=fit_model.bounds,
            Dfun=dfun,
            **self.fit_pars
        )

        if (self.use_noise_image or self.full_errors
                or noise_autocovs is not None):
            apply_noise_cov(
                fit_model=fit_model, result=result,
                full_errors=self.full_errors,
                use_noise_image=self.use_noise_image,
                noise_autocovs=noise_autocovs,
            )

        fit_model.set_fit_result(result)
        return fit_model

    def _get_noise_autocovs(self, nband):
        """
        the noise autocovariance of each band, or None when not
        sent: one array is used for every band
        """
        acov = self.noise_autocov
        if acov is None:
            return None
        if isinstance(acov, np.ndarray) and acov.ndim == 2:
            return [acov] * nband
        if len(acov) != nband:
            raise ValueError(
                'got %d noise_autocov arrays for %d bands' % (
                    len(acov), nband,
                )
            )
        return list(acov)

    def _make_fit_model(self, obs, guess):
        return FitModel(
            obs=obs, model=self.model, guess=guess, prior=self.prior,
        )


class CoellipFitter(Fitter):
    """
    class to perform a fit using a model of coelliptical gaussians

    Parameters
    ----------
    ngauss: int
        The number of coelliptical gaussians to fit
    prior: ngmix prior
        A prior for fitting
    fit_pars: dict
        Parameters to send to the leastsq fitting routine
    """

    def __init__(self, ngauss, prior=None, fit_pars=None):
        self._ngauss = ngauss
        super().__init__(model="coellip", prior=prior, fit_pars=fit_pars)

    def _make_fit_model(self, obs, guess):
        return CoellipFitModel(
            obs=obs, ngauss=self._ngauss, guess=guess, prior=self.prior,
        )


class PSFFluxFitter(object):
    """
    Calculate a psf flux or template flux.  We fix the center, so this is
    linear.  This uses a simple cross-correlation between model and data.

    The center of the jacobian(s) must point to a common place on the sky, and
    if the center is input (to reset the gmix centers),) it is relative to that
    position

    Parameters
    -----------
    do_psf: bool, optional
        If True, use the gaussian mixtures in the psf observation as templates.
        In this mode the code calculates a "psf flux".  If set for False,
        templates are taken from the primary observations. Default True.
    normalize_psf: True or False
        if True, then normalize PSF gmix to flux of unity, otherwise use input
        normalization.  Default True
    """

    def __init__(self, do_psf=True, normalize_psf=True):
        self.do_psf = do_psf
        self.normalize_psf = normalize_psf

    def go(self, obs):
        """
        perform the template flux fit and return the result

        Returns
        --------
        a dict-like which contains the result as well as functions used for the
        fitting. The class is TemplateFluxFitModel
        """
        fit_model = PSFFluxFitModel(
            obs=obs, do_psf=self.do_psf, normalize_psf=self.normalize_psf,
        )
        fit_model.go()
        return fit_model
