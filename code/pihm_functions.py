import numpy as np
import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import scipy.optimize as opt
import scipy.integrate as integrate
from numba import njit
from copy import deepcopy

@njit
def surv_function(x, T, a, b, r, tol=1e-15):
    """
    Time varying survival function given observed infection intensity x

    Parameters
    ----------
    x : float
        Observed infection intensity on the log scale
    T : float
        Time between initial point and when x was observed
    a : float
        When b is 1, a is the increase in moratlity rate with a one
        unit increase in load on the natural scale
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.

    Returns
    -------
    : float
        Survival probability at load x, T time units after the initial
        infection. 
    """
    bp = np.exp(b)
    x_init = x - r*T
    coef = (a * bp**(x_init)) / (r*np.log(bp)) *  (bp**(r*T) - 1)
    return(np.exp(-(coef)))

def ld50(T, a, b, r):
    """
    Calculate the LD50 after T time units
    """

    p1 = (r*b)/ a 
    p2 = -np.log(0.5) / (np.exp(b*r*T) - 1)
    return(np.log(p1*p2) / b)

@njit
def a_from_ld50(ld50, T, b, r):
    """
    Get a from other parameters
    """

    return(((r*b) / np.exp(b*ld50)) * ((-np.log(0.5)) / (np.exp(b*r*T) - 1)))


@njit
def normalization_fxn(x, T, a, b, r, mu0, sigma0):
    """
    Normalization function. The probability density of observing an initial load
    x - r*T and the individual surviving until time T, not conditioned on 
    survival. Function used to normalize.

    Parameters
    ----------
    x : float
        Observed infection intensity on the log scale
    T : float
        Time between initial point and when x was observed
    a : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = exp(1), there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.

    Returns
    -------
    : float

    """
    
    norm = np.exp(normal_logpdf(x - r*T, mu=mu0, sigma=sigma0))
    surv = surv_function(x, T, a, b, r)
    return(surv*norm)


@njit
def normalization_fxn_nonnormal_start(x, T, a, b, r, T0, a0, b0, r0, mu0, sigma0):
    """
    Normalization function for a non-normal starting distribution. 
    The probability density of observing an initial load
    x - r*T and the individual surviving until time T, not conditioned on 
    survival. Function used to normalize.

    Parameters
    ----------
    x : float
        Observed infection intensity on the log scale
    T, T0 : float
        T0 is the time between the initial observation at t = 0 and the first change 
        point.  T is the time since T0 when parasite-induced mortality can
        change.
    a, a0 : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale. a0 defines mortality
        between 0 and T0.  a defines mortality between T0 and T.
    b, b0 : float
        Determines the steepness of the load-dependent survival function.
        When b = exp(1), there is a linear relationship between survival
        and load. b0 applies from 0 to T0 and b applies from T0 to T.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.

    Returns
    -------
    : float

    """
    
    start_pdf = conditional_surv_pdf(x - r*T, T0, a0, b0, r0, mu0, sigma0) #np.exp(normal_logpdf(x - r*T, mu=mu0, sigma=sigma0))
    surv = surv_function(x, T, a, b, r)
    return(surv*start_pdf)

@njit
def conditional_surv_pdf(x, T, a, b, r, mu0, sigma0, h=0.1, blower=-10, bupper=20):
    """
    The probability density of observing a fish with load x, T time units 
    after entering the river.

    Parameters
    ----------
    x : float
        Observed infection intensity on the log scale
    T : float
        Time between initial point and when x was observed
    a : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    blower : float
        The lower bound of the integral. Default -10.
    bupper : float
        The upper bound of the integral, Default 20
    h : float
        The step size for approximating the intergral

    Returns
    -------
    : float

    """
    
    numerator = normalization_fxn(x, T, a, b, r, mu0, sigma0)

    xvals = np.arange(blower + (h / 2), bupper + (h / 2), step=h)
    denominator = np.sum(np.array([normalization_fxn(tx, T, a, b, r, mu0, sigma0)*h for tx in xvals]))
    
    return(numerator / denominator)


@njit
def conditional_surv_nonnormal_start_pdf(x, T, a, b, r, T0, a0, b0, r0, mu0, sigma0, h=0.1, blower=-10, bupper=20):
    """
    The probability density of observing x parasites at time T + T0, after 
    potential parasite-induced mortality and growth from 0 to T0. This is 
    different that conditional_surv_pdf because it allows you to "start" from
    a truncated distribution, rather than a normal distribution.

    Parameters
    ----------
    x : float
        Observed infection intensity on the log scale at time T + T0.
    T, T0 : float
        T0 is the time between the initial observation at t = 0 and the first change 
        point.  T is the time since T0 when parasite-induced mortality can
        change. T + T0 is the time when x was observed.
    a, a0 : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale. a0 defines mortality
        between 0 and T0.  a defines mortality between T0 and T.
    b, b0 : float
        Determines the steepness of the load-dependent survival function.
        When b = exp(1), there is a linear relationship between survival
        and load. b0 applies from 0 to T0 and b applies from T0 to T.
    r, r0 : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    blower : float
        The lower bound of the integral. Default -10.
    bupper : float
        The upper bound of the integral, Default 20
    h : float
        The step size for approximating the intergral


    Returns
    -------
    : float

    """
    
    numerator = normalization_fxn_nonnormal_start(x, T, a, b, r, T0, a0, b0, r0, mu0, sigma0)
    

    xvals = np.arange(blower + (h / 2), bupper + (h / 2), step=h)
    denominator = np.sum(np.array([normalization_fxn_nonnormal_start(tx, T, a, b, r, T0, a0, b0, r0, mu0, sigma0)*h for tx in xvals]))
    
    return(numerator / denominator)


@njit
def survival_prob(T, a, b, r, mu0, sigma0, h=0.1, blower=-10, bupper=20):
    """
    Time-dependent survival probability given a normal starting distribution.

    Parameters
    ----------
    T : float
        Time between the initial point and when sampling occurs
    a : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale.
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    blower : float
        The lower bound of the integral. Default -10.
    bupper : float
        The upper bound of the integral, Default 20
    h : float
        The step size for approximating the intergral

    """

    xvals = np.arange(blower + (h / 2), bupper + (h / 2), step=h)
    surv_prob = np.sum(np.array([normalization_fxn(tx, T, a, b, r, mu0, sigma0)*h for tx in xvals]))

    return(surv_prob)


@njit
def survival_prob_nonnormal(T, a, b, r, T0, a0, b0, r0, mu0, sigma0, h=0.1, blower=-10, bupper=20):
    """
    Time-dependent survival probability given a non-normal starting distribution.

    Parameters
    ----------
    T, T0 : float
        T0 is the time between the initial observation at t = 0 and the first change 
        point.  T is the time since T0 when parasite-induced mortality can
        change. T + T0 is the time when x was observed.
    a, a0 : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale. a0 defines mortality
        between 0 and T0.  a defines mortality between T0 and T.
    b, b0 : float
        Determines the steepness of the load-dependent survival function.
        When b = exp(1), there is a linear relationship between survival
        and load. b0 applies from 0 to T0 and b applies from T0 to T.
    r, r0 : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    blower : float
        The lower bound of the integral. Default -10.
    bupper : float
        The upper bound of the integral, Default 20
    h : float
        The step size for approximating the intergral

    """

    xvals = np.arange(blower + (h / 2), bupper + (h / 2), step=h)
    surv_prob = np.sum(np.array([normalization_fxn_nonnormal_start(tx, T, a, b, r, T0, a0, b0, r0, mu0, sigma0)*h for tx in xvals]))
    #denominator = integrate.quad(normalization_fxn, -20, 20, args=(T, a, b, r, mu0, sigma0))[0]

    return(surv_prob)
    

def conditional_surv_rvs(T, a, b, r, mu0, sigma0, size=1):
    """
    Draw random obesrvations for the conditional survival distribution

    Parameters
    ----------
    T : float
        Time between initial point and when x was observed
    a : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    size : int
        Number of random variables to return

    Returns
    -------
    : float or array
        Random draws from the conditional distribution

    """
    
    vals = np.linspace(-20, 20, num=5000)
    dx = vals[1] - vals[0]
    pdf = conditional_surv_pdf(vals, T, a, b, r, mu0, sigma0)
    cdf = np.cumsum(pdf*dx)
    rand_unif = np.random.rand(size)
    rand_numbers = vals[np.searchsorted(cdf, rand_unif)]
    return(rand_numbers)


def conditional_surv_nonnormal_start_rvs(T, a, b, r, T0, a0, b0, r0, mu0, sigma0, size=1):
    """
    Draw random observations for the conditional survival distribution given
    a non-normal starting distribution.

    Parameters
    ----------
    T, T0 : float
        T0 is the time between the initial observation at t = 0 and the first change 
        point.  T is the time since T0 when parasite-induced mortality can
        change. T + T0 is the time when x was observed.
    a, a0 : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale. a0 defines mortality
        between 0 and T0.  a defines mortality between T0 and T.
    b, b0 : float
        Determines the steepness of the load-dependent survival function.
        When b = exp(1), there is a linear relationship between survival
        and load. b0 applies from 0 to T0 and b applies from T0 to T.
    r, r0 : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    size : int
        Number of random variables to return

    Returns
    -------
    : float or array
        Random draws from the conditional distribution

    """
    
    vals = np.linspace(-20, 20, num=5000)
    dx = vals[1] - vals[0]
    pdf = conditional_surv_nonnormal_start_pdf(vals, T, a, b, r, T0, a0, b0, r0, mu0, sigma0)
    cdf = np.cumsum(pdf*dx)
    rand_unif = np.random.rand(size)
    rand_numbers = vals[np.searchsorted(cdf, rand_unif)]
    return(rand_numbers)

@njit
def ll_mort(a, b, r, mu0, sigma0, data, T):
    """
    Log-likelihood given parameters post-mortality at time T

    Parameters
    ----------
    a : float
        When b is np.exp(1), a is the increase in moratlity rate with a one
        unit increase in load on the natural scale
    b : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load.
    r : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    T : float
        Time between initial point and when x was observed
    data : array-like
        Observed sample at time T
    """
    return(np.sum(np.log(conditional_surv_pdf(data, T, a, b, r, mu0, sigma0))))

@njit
def ll_premort(mu0, sigma0, data):
    """
    Log-likelihood given the parameters of the pre-mortality at t = 0

    Parameters
    ----------
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    data : array-like
        Number of samples pre mortality. Parasite intensity on the log scale
    """

    return(np.sum(normal_logpdf(data, mu=mu0, sigma=sigma0)))

@njit
def full_ll(a, b, r, mu0, sigma0, data_pre, data_post, T):
    """
    Full log-likelihood. Combines the mortality likelihood and pre-mortality
    likelihood.
    """

    ll1 = ll_mort(a, b, r, mu0, sigma0, data_post, T)
    ll2 = ll_premort(mu0, sigma0, data_pre)
    return(ll1 + ll2)


@njit
def ll_mort2(a2, b2, r2, T2, data2, a1, b1, r1, T1, data1, mu0, sigma0, data0):
    """
    Log-likelihood given two post mortality samples and a pre-mortality sample

    Parameters
    ----------
    a1, a2 : float
        When b is np.exp(1), a is the increase in mortality rate with a one
        unit increase in load on the natural scale. a1 is the mortality
        parameter between t = 0 and T1.  a2 is the mortality parameter between
        T1 and T2.
    b1, b2 : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load. b1 is the steepness in the mortality
        function between t = 0 and T1.  b2 is the steepness in the mortality  
        function between T1 and T2.
    r1, r2 : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match. r1 is the growth rate between t = 0 and T1 and r2 is
        the growth rate between T1 and T2.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    T1, T2 : float
        T1 is the period of time between t = 0 and T1. T2 is the period of time
        between T1 and T2.  Samples are taken at T1 and T1 + T2.
    data0, data1, data2 : array-like
        Observed log parasite intensity at t = 0, T1, and T1 + T2.
    """

    ll0 = np.sum(normal_logpdf(data0, mu0, sigma0))
    ll1 = np.sum(np.log(conditional_surv_pdf(data1, T1, a1, b1, r1, mu0, sigma0)))
    ll2 = np.sum(np.log(conditional_surv_nonnormal_start_pdf(data2, T2, a2, b2, r2, T1, a1, b1, r1, mu0, sigma0)))

    return(ll0 + ll1 + ll2)


@njit
def ll_mort2_mixture(a2, b2, r2, T2, data2, a1, b1, r1, T1, data1, mu0, sigma0, data0, beta0):
    """
    Log-likelihood for mixture distribution on mortality

    Parameters
    ----------
    a1, a2 : float
        When b is np.exp(1), a is the increase in mortality rate with a one
        unit increase in load on the natural scale. a1 is the mortality
        parameter between t = 0 and T1.  a2 is the mortality parameter between
        T1 and T2.
    b1, b2 : float
        Determines the steepness of the load-dependent survival function.
        When b = 1, there is a linear relationship between survival
        and load. b1 is the steepness in the mortality
        function between t = 0 and T1.  b2 is the steepness in the mortality  
        function between T1 and T2.
    r1, r2 : float
        The pathogen growth rate after the inital time point. Units on r and T 
        need to match. r1 is the growth rate between t = 0 and T1 and r2 is
        the growth rate between T1 and T2.
    mu0 : float
        Mean (on log scale) of pathogen intensity prior to any mortality or
        growth occurring
    sigma0 : float
        Standard deviation (on log scale) of pathogen intensity prior to any 
        mortality or growth ocurring.
    T1, T2 : float
        T1 is the period of time between t = 0 and T1. T2 is the period of time
        between T1 and T2.  Samples are taken at T1 and T1 + T2.
    data0, data1, data2 : array-like
        Observed log parasite intensity at t = 0, T1, and T1 + T2.
    beta0 : float
        The mixture probability on the logit scale.  The mixture only applies
        to the distribution between T1 and T2.
    """


    phi = (1 / (1 + np.exp(-beta0)))

    # Log-likelihood 1
    ll0 = np.sum(normal_logpdf(data0, mu0, sigma0))

    # Log-likelihood 2
    ll1 = np.sum(np.log(conditional_surv_pdf(data1, T1, a1, b1, r1, mu0, sigma0)))

    # Log-likelihood 3: Mixture distribution
    like2_part1 = (1 - phi) * conditional_surv_nonnormal_start_pdf(data2, T2, a2, b2, r2, T1, a1, b1, r1, mu0, sigma0)
    like2_part2 = phi * conditional_surv_pdf(data2 - r2*T2, T1, a1, b1, r1, mu0, sigma0) #
    ll2 = np.sum(np.log(like2_part1 + like2_part2))

    return(ll0 + ll1 + ll2)


@njit
def normal_logpdf(x, mu=0.0, sigma=1.0):
    """
    Compute the log PDF of a normal distribution at value(s) x. This is 
    just for use with numba.

    Parameters
    ----------
    x : scalar or array-like
        Value(s) at which to compute the log PDF
    mu : float
        Mean of the normal distribution
    sigma : float
        Standard deviation of the normal distribution (must be > 0)

    Returns
    -------
    : float 
        scalar or array of log PDF values
    """

    logpdf = -0.5 * np.log(2 * np.pi) - np.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2
    return(logpdf)


def invlogit(x):
    """ Inverse logistic """
    return(1 / (1 + np.exp(-x)))


def run_metropolis_mcmc_basic_fixed_b(before_sample, mort_sample, T, priors, 
                                      iterations, sigma, b=10, 
                                      init_params=np.array([0, 0, 0, 0])):
    """
    Model fitting function for a simple 2 sample design with before mortality
    samples and post-mortality sampels

    The order of the input parameters is: [log10(a), loge(r), mu0, loge(sigma0)]

    Adaptive tuning of the MCMC algorithm happens over the first 4000 iterations.
    These are warm-up samples and should be discarded during inference.

    Parameters
    ----------
    before_sample : array-like
        Log parasite intensity samples prior to mortality
    mortality_sample : array-like
        Log parasite intensity samples with T time units of potential mortality
    T : float
        The time since t = 0 when the cross-sectional samples were taken
    priors : list
        A list of frozen scipy distributions IN THE SAME ORDER as the parameters.
            log10(a), loge(r), mu0, loge(sigma)
        E.g., [stats.norm(loc=0, scale=1), 
               stats.norm(loc=0, scale=1), 
               stats.norm(loc=0, scale=1),
               stats.norm(loc=0, scale=1)]
               Puts standard normal distributions on all transformed parameters
    iterations : int 
        The number of iterations to run INCLUDING 4000 warm-up samples. Should 
        be greater than 4000.
    sigma : float
        The initial MCMC tuning step size
    b : float
        A fixed value for the steepness of the mortality function
    init_params : array-like
        The starting values of the parameters in the order: 
        [log10(a), loge(r), mu0, loge(sigma)]

    Returns
    -------
    : tuple
        (params, all_lls)
            params: an iterations + 1 x 4 array holding the posterior parameter samples
            all_lls : The log-likelihoods + prior for all parameters (len(iterations + 1))
    
    """
    
    params = np.empty((iterations + 1, len(priors)))
    all_lls = np.empty(iterations + 1)
    acceptance = np.empty(iterations)
    
    # Draw the initial parameters
    params[0, :] = init_params

    for i in range(iterations):

        if i % 100 == 0:
            print("Iteration {0}".format(i))
        current_params = params[i, :]

        # Compute log-likelihood
        prior_ll_current = np.sum([pp.logpdf(c) for pp, c in zip(priors, current_params)])

        # Don't compute this more than once if you don't have to
        if i == 0:
            full_loglik_current = full_ll(10**(current_params[0]), b, np.exp(current_params[1]), current_params[2], np.exp(current_params[3]), before_sample, mort_sample, T)
            full_loglik_current += prior_ll_current
            all_lls[i] = full_loglik_current
        else:
            full_loglik_current = all_lls[i]

        # Set-up adaptive sampler. 2.4 is from Gelman
        tune = 2.4
        if i < 1000:
            proposed_params = np.random.multivariate_normal(current_params, np.diag(np.repeat(sigma, len(current_params))), size=1).ravel()
        elif i >= 1000 and i < 2000:
            if i == 1000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[:1000, :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[:1000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 2000 and i < 3000:
            if i == 2000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[1000:2000, :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[1000:2000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 3000 and i < 4000:
            if i == 3000:
                if np.mean(acceptance[2000:3000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[2000:3000, :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[2000:3000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        else:
            if i == 4000:
                if np.mean(acceptance[3000:4000]) < 0.2:
                    tune = 1.2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[3000:4000, :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[3000:4000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel() 


        prior_ll_proposed = np.sum([pp.logpdf(c) for pp, c in zip(priors, proposed_params)])
        full_loglik_proposed = full_ll(10**(proposed_params[0]), b, np.exp(proposed_params[1]), proposed_params[2], np.exp(proposed_params[3]), before_sample, mort_sample, T)
        full_loglik_proposed += prior_ll_proposed

        logr = full_loglik_proposed - full_loglik_current
        logu = np.log(np.random.rand())

        if logu < logr:
            params[i + 1, :] = proposed_params
            all_lls[i + 1] = full_loglik_proposed
            acceptance[i] = 1
        else:
            params[i + 1, :] = current_params
            all_lls[i + 1] = full_loglik_current
            acceptance[i] = 0
            
    return((params, all_lls))

def fit_model_two_samples_fixed_b(before_sample, mort_sample1, mort_sample2, 
                                  T1, T2, priors, iterations, sigma, 
                                  b=10, 
                                  init_params=np.array([0, 0, 0, 0, 0, 0])):
    """
    MCMC algorithm for sampling six parameters from the two time-step
    conditional survival distribution. 


    Order of init_parameters: log10(a0), log(r0), log10(a1), log(r1), mu0, logsigma0

    Note that a0, r0 are for the time period t = 0 to T1 and a1, r1 are for the
    time period T1 to T1 + T2

    Discard the first 5000 parameters as they are part of the tuning.

    Parameters
    ----------
    before_sample : array-like
        The log parasite intensity samples at time t = 0, prior to mortality
    mort_sample1 : array-like
        The log parasite intensities at time T1 on surviving hosts
    mort_sample2 : array-like
        The log parasite intensities at time T1 + T2 on surviving hosts
    T1 : float
        Time since t = 0
    T2 : float
        Time since T1
    priors : list
        List of scipy distributions in the same order as init_params
    iterations : int
        Number of MCMC iterations to run. The first 5000 are warmup, so discard.
    sigma : float
        Initial proposal step size.  This will be tuned
    b : float
        The fixed value of the steepness of the parasite-induced mortality function
    init_params : array-like
        Starting values of parameters that will be estimated. The order is
        log10(a0), log(r0), log10(a1), log(r1), mu0, log(sigma0)

    Returns
    -------
    : tuple
        (params, all_lls)
            params: an iterations + 1 x 6 array holding the posterior parameter samples
            all_lls : The log-likelihoods + prior for all parameters (len(iterations + 1))
    """
    
    params = np.empty((iterations + 1, len(priors)))
    all_lls = np.empty(iterations + 1)
    acceptance = np.empty(iterations)

    # Draw the initial parameters
    #init_params = [s.rvs(size=1)[0] for s in priors]
    params[0, :] = init_params #init_params


    for i in range(iterations):

        if i % 100 == 0:
            print("Iteration {0}".format(i))
        current_params = params[i, :]

        # Compute log-likelihood
        prior_ll_current = np.sum([pp.logpdf(c) for pp, c in zip(priors, current_params)])

        # Don't compute this more than once if you don't have to
        if i == 0:

            try:
                full_loglik_current = ll_mort2(10**(current_params[2]), b, np.exp(current_params[3]), T2, mort_sample2, 
                                               10**(current_params[0]), b, np.exp(current_params[1]), T1, mort_sample1,
                                                current_params[4], np.exp(current_params[5]), before_sample)
            except ZeroDivisionError:
                full_loglik_current = -np.inf

            full_loglik_current += prior_ll_current
            all_lls[i] = full_loglik_current
        else:
            full_loglik_current = all_lls[i]

        # Set-up adaptive sampler. 2.4 is from Gelman
        tune = 2.4
        if i < 1000:
            proposed_params = np.random.multivariate_normal(current_params, np.diag(np.repeat(sigma, len(current_params))), size=1).ravel()
        elif i >= 1000 and i < 2000:
            if i == 1000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[:1000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[:1000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 2000 and i < 3000:
            if i == 2000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[1000:2000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[1000:2000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 3000 and i < 4000:
            if i == 3000:
                if np.mean(acceptance[2000:3000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[2000:3000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[2000:3000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 4000 and i < 5000:
            if i == 4000:
                if np.mean(acceptance[3000:4000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[3000:4000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[3000:4000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        else:
            if i == 5000:
                if np.mean(acceptance[4000:5000]) < 0.2:
                    tune = 1.2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[4000:5000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[4000:5000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel() 


        prior_ll_proposed = np.sum([pp.logpdf(c) for pp, c in zip(priors, proposed_params)])

        try:
            full_loglik_proposed = ll_mort2(10**(proposed_params[2]), b, np.exp(proposed_params[3]), T2, mort_sample2, 
                                            10**(proposed_params[0]), b, np.exp(proposed_params[1]), T1, mort_sample1,
                                            proposed_params[4], np.exp(proposed_params[5]), before_sample) #full_ll(10**(proposed_params[0]), b, np.exp(proposed_params[1]), proposed_params[2], np.exp(proposed_params[3]), before_sample, mort_sample, T)
        except ZeroDivisionError:
            full_loglik_proposed = -np.inf
        full_loglik_proposed += prior_ll_proposed

        logr = full_loglik_proposed - full_loglik_current
        logu = np.log(np.random.rand())

        if logu < logr:
            params[i + 1, :] = proposed_params
            all_lls[i + 1] = full_loglik_proposed
            acceptance[i] = 1
        else:
            params[i + 1, :] = current_params
            all_lls[i + 1] = full_loglik_current
            acceptance[i] = 0
            
    return((params, all_lls))


def fit_model_two_samples_fixed_b_mixture(before_sample, mort_sample1, mort_sample2, 
                                          T1, T2, priors, iterations, sigma, 
                                          b=10, 
                                          init_params=np.array([0, 0, 0, 0, 0, 0, 0]),
                                          tuning_iterations=5000):
    """
    MCMC algorithm for sampling seven parameters from the two time-step
    conditional survival distribution with a mixture distribution on T2 samples.

    The mixture distribution allows samples taken at time T1 + T2 to be drawn
    from two different distributions with some probability phi.

    Order of init_parameters: log10(a0), log(r0), log10(a1), log(r1), mu0, log(sigma0), logit(phi)

    Discard the first `tuning_iterations` parameters as they are part of the tuning.

    Parameters
    ----------
    before_sample : array-like
        The log parasite intensity samples at time t = 0, prior to mortality
    mort_sample1 : array-like
        The log parasite intensities at time T1 on surviving hosts
    mort_sample2 : array-like
        The log parasite intensities at time T1 + T2 on surviving hosts
    T1 : float
        Time since t = 0
    T2 : float
        Time since T1
    priors : list
        List of scipy distributions in the same order as init_params
    iterations : int
        Number of MCMC iterations to run. The first `tuning_iterations` are warmup, so discard.
    sigma : float
        Initial proposal step size.  This will be tuned
    b : float
        The fixed value of the steepness of the parasite-induced mortality function
    init_params : array-like
        Starting values of parameters that will be estimated. The order is
        log10(a0), log(r0), log10(a1), log(r1), mu0, logsigma0, logit(phi)
    tuning_iterations : int
        The number of tuning iterations to use. The mixture distribution can
        be hard to fit with low sample sizes due to identifiability issues.

    Returns
    -------
    : tuple
        (params, all_lls)
            params: an (iterations + 1) x 7 array holding the posterior parameter samples
            all_lls : The log-likelihoods + prior for all parameters (len(iterations + 1))
    """
    
    params = np.empty((iterations + 1, len(priors)))
    all_lls = np.empty(iterations + 1)
    acceptance = np.empty(iterations)

    # Draw the initial parameters
    #init_params = [s.rvs(size=1)[0] for s in priors]

    params[0, :] = init_params #init_params
    tune = 2.4
    updates = (tuning_iterations / 1000) - 1
    tuning_history = np.zeros(np.int64(updates))
    tuning_history[0] = 2.4

    for i in range(iterations):

        if i % 100 == 0:
            print("Iteration {0}".format(i))
        current_params = params[i, :]

        # Compute log-likelihood
        prior_ll_current = np.sum([pp.logpdf(c) for pp, c in zip(priors, current_params)])

        # Don't compute this more than once if you don't have to
        if i == 0:

            try:
                full_loglik_current = ll_mort2_mixture(10**(current_params[2]), b, np.exp(current_params[3]), T2, mort_sample2, 
                                                       10**(current_params[0]), b, np.exp(current_params[1]), T1, mort_sample1,
                                                       current_params[4], np.exp(current_params[5]), before_sample, current_params[6])
            except ZeroDivisionError:
                full_loglik_current = -np.inf

            full_loglik_current += prior_ll_current
            all_lls[i] = full_loglik_current
        else:
            full_loglik_current = all_lls[i]

        # Set-up adaptive sampler. 2.4 is from Gelman
        # Arbitrarily long tuning

        if i < 1000:
            proposed_params = np.random.multivariate_normal(current_params, np.diag(np.repeat(sigma, len(current_params))), size=1).ravel()
        elif i >= 1000 and i < tuning_iterations:

            step = np.int64(np.floor(i / 1000)) # Figure out where we are in terms of updates
            mod_step = i % 1000 # Figure out if we are at the beginning of a 1000 iteration interval. This is where we update

            # This means we update Sigma
            if mod_step == 0:

                if np.mean(acceptance[((step - 1) * 1000):(step * 1000)]) < 0.2 and step > 1:
                    tune = tuning_history[step - 2] * 0.83
                    tuning_history[step - 1] = tune
                    print("Update tune")
                elif np.mean(acceptance[((step - 1) * 1000):(step * 1000)]) > 0.2 and step > 1: 
                    tune = 2.4 #tuning_history[step - 2]
                    tuning_history[step - 1] = tune
                else:
                    tune = 2.4
                    tuning_history[step - 1] = tune
                Sigma = (tune**2 / len(current_params)) * np.cov(params[((step - 1) * 1000):(step * 1000), :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[((step - 1) * 1000):(step * 1000)])))
                print(tuning_history)

            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        else:
            # Final tuning step
            step = np.int64(np.floor(i / 1000)) # Figure out where we are in terms of updates
            if i == tuning_iterations:
                if np.mean(acceptance[(tuning_iterations - 1000):tuning_iterations]) < 0.2:
                    tune = tuning_history[step - 2] * 0.83
                    print("Update tune")
                else:
                    tune = 2.4
                Sigma = (tune**2 / len(current_params)) * np.cov(params[(tuning_iterations - 1000):(tuning_iterations), :].T)
                print("Acceptance rate is {0}".format(np.mean(acceptance[(tuning_iterations - 1000):(tuning_iterations)])))
                print(tuning_history)
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel() 


        prior_ll_proposed = np.sum([pp.logpdf(c) for pp, c in zip(priors, proposed_params)])

        try:
            full_loglik_proposed = ll_mort2_mixture(10**(proposed_params[2]), b, np.exp(proposed_params[3]), T2, mort_sample2, 
                                                    10**(proposed_params[0]), b, np.exp(proposed_params[1]), T1, mort_sample1,
                                                    proposed_params[4], np.exp(proposed_params[5]), before_sample, proposed_params[6]) #full_ll(10**(proposed_params[0]), b, np.exp(proposed_params[1]), proposed_params[2], np.exp(proposed_params[3]), before_sample, mort_sample, T)
        except ZeroDivisionError:
            full_loglik_proposed = -np.inf


        full_loglik_proposed += prior_ll_proposed

        # print((full_loglik_current, full_loglik_proposed))

        logr = full_loglik_proposed - full_loglik_current
        logu = np.log(np.random.rand())

        if logu < logr:
            params[i + 1, :] = proposed_params
            all_lls[i + 1] = full_loglik_proposed
            acceptance[i] = 1
            # print("Accepted")
        else:
            params[i + 1, :] = current_params
            all_lls[i + 1] = full_loglik_current
            acceptance[i] = 0
            # print("Rejected")
            
    return((params, all_lls))





def fit_model_two_samples_fixed_b_fixed_a(before_sample, mort_sample1, mort_sample2, 
                                  T1, T2, priors, iterations, sigma, 
                                  b=10, log10a=-10000,
                                  init_params=np.array([0, 0, 0, 0])):
    """
    MCMC algorithm for sampling four parameters from the two time-step
    conditional survival distribution. This fitting procedure fixes the
    parameters a and b across time points so that no parasite mortality can
    easily be enforced.

    Order of init_params: log(r0), log(r1), mu0, log(sigma0)

    The first 5000 samples are warm-up and tuning do discard

    Parameters
    ----------
    before_sample : array-like
        The log parasite intensity samples at time t = 0, prior to mortality
    mort_sample1 : array-like
        The log parasite intensities at time T1 on surviving hosts
    mort_sample2 : array-like
        The log parasite intensities at time T1 + T2 on surviving hosts
    T1 : float
        Time since t = 0
    T2 : float
        Time since T1
    priors : list
        List of scipy distributions in the same order as init_params
    iterations : int
        Number of MCMC iterations to run. The first 5000 are warmup, so discard.
    sigma : float
        Initial proposal step size.  This will be tuned
    b : float
        The fixed value of the steepness of the parasite-induced mortality function
    log10a : The float
        The fixed value of log10 a. A really small number means 
        effectively no parasite-induced mortality.
    init_params : array-like
        Starting values of parameters that will be estimated. The order is
        log(r0), log(r1), mu0, log(sigma0).
    """
    
    params = np.empty((iterations + 1, len(priors)))
    all_lls = np.empty(iterations + 1)
    acceptance = np.empty(iterations)

    # Draw the initial parameters
    #init_params = [s.rvs(size=1)[0] for s in priors]
    params[0, :] = init_params #init_params


    for i in range(iterations):

        if i % 100 == 0:
            print("Iteration {0}".format(i))
        current_params = params[i, :]

        # Compute log-likelihood
        prior_ll_current = np.sum([pp.logpdf(c) for pp, c in zip(priors, current_params)])

        # Don't compute this more than once if you don't have to
        # a, b, r, a0, b0, r0, mu0, sigma0, data, data0, T, T0
        # a, b, r, T, data, a0, b0, r0, T0, data0, mu0, sigma0
        if i == 0:

            try:
                full_loglik_current = ll_mort2(10**(log10a), b, np.exp(current_params[1]), T2, mort_sample2, 
                                               10**(log10a), b, np.exp(current_params[0]), T1, mort_sample1,
                                                current_params[2], np.exp(current_params[3]), before_sample)
            except ZeroDivisionError:
                full_loglik_current = -np.inf

            full_loglik_current += prior_ll_current
            all_lls[i] = full_loglik_current
        else:
            full_loglik_current = all_lls[i]

        # Set-up adaptive sampler. 2.4 is from Gelman
        tune = 2.4
        if i < 1000:
            proposed_params = np.random.multivariate_normal(current_params, np.diag(np.repeat(sigma, len(current_params))), size=1).ravel()
        elif i >= 1000 and i < 2000:
            if i == 1000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[:1000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[:1000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 2000 and i < 3000:
            if i == 2000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[1000:2000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[1000:2000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 3000 and i < 4000:
            if i == 3000:
                if np.mean(acceptance[2000:3000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[2000:3000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[2000:3000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 4000 and i < 5000:
            if i == 4000:
                if np.mean(acceptance[3000:4000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[3000:4000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[3000:4000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        else:
            if i == 5000:
                if np.mean(acceptance[4000:5000]) < 0.2:
                    tune = 1.2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[4000:5000, :].T)
                # Sigma[Sigma > 10] = 10
                # Sigma[Sigma < -10] = -10
                print("Acceptance rate is {0}".format(np.mean(acceptance[4000:5000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel() 


        prior_ll_proposed = np.sum([pp.logpdf(c) for pp, c in zip(priors, proposed_params)])

        try:
            full_loglik_proposed = ll_mort2(10**(log10a), b, np.exp(proposed_params[1]), T2, mort_sample2, 
                                            10**(log10a), b, np.exp(proposed_params[0]), T1, mort_sample1,
                                            proposed_params[2], np.exp(proposed_params[3]), before_sample) #full_ll(10**(proposed_params[0]), b, np.exp(proposed_params[1]), proposed_params[2], np.exp(proposed_params[3]), before_sample, mort_sample, T)
        except ZeroDivisionError:
            full_loglik_proposed = -np.inf
        full_loglik_proposed += prior_ll_proposed

        logr = full_loglik_proposed - full_loglik_current
        logu = np.log(np.random.rand())

        if logu < logr:
            params[i + 1, :] = proposed_params
            all_lls[i + 1] = full_loglik_proposed
            acceptance[i] = 1
        else:
            params[i + 1, :] = current_params
            all_lls[i + 1] = full_loglik_current
            acceptance[i] = 0
            
    return((params, all_lls))



def run_metropolis_mcmc(before_sample, mort_sample, T, priors, iterations, sigma, init_params=np.array([0, 0, 0, 0, 0])):
    """
    MCMC model fitting procedure for the simplest model with all parameters 
    and two samples -- a before mortality sample and and after mortality sample
    at time T.  This function is used for testing that our approach works
    on simulated data.  This also allows us to test the ability to uniquely
    identify a, b, and r.

    Order of parameters: log10(a), log(b - 1), log(r), mu0, log(sigma0)

    Note the transformation on b allow the transformed parameter to range from
    -infty to infty.

    Parameters
    ----------
    before_sample : array-like
        The log parasite intensity samples at time t = 0, prior to mortality
    mort_sample : array-like
        The log parasite intensities at time T on surviving hosts
    T1: float
        Time since t = 0
    priors : list
        List of scipy distributions in the same order as init_params
    iterations : int
        Number of MCMC iterations to run. The first 4000 are warmup, so discard.
    sigma : float
        Initial proposal step size.  This will be tuned
    init_params : array-like
        Starting values of parameters that will be estimated. The order is
        log10(a), log(b - 1), log(r), mu0, log(sigma0)

    """
    
    params = np.empty((iterations + 1, len(priors)))
    all_lls = np.empty(iterations + 1)
    acceptance = np.empty(iterations)
    
    # Draw the initial parameters
    #init_params = [s.rvs(size=1)[0] for s in priors]
    params[0, :] = init_params #init_params

    for i in range(iterations):

        if i % 100 == 0:
            print("Iteration {0}".format(i))
        current_params = params[i, :]

        # Compute log-likelihood
        prior_ll_current = np.sum([pp.logpdf(c) for pp, c in zip(priors, current_params)])

        # Don't compute this more than once if you don't have to
        if i == 0:
            full_loglik_current = full_ll(10**(current_params[0]), np.exp(current_params[1]) + 1, np.exp(current_params[2]), current_params[3], np.exp(current_params[4]), before_sample, mort_sample, T)
            full_loglik_current += prior_ll_current
            all_lls[i] = full_loglik_current
        else:
            full_loglik_current = all_lls[i]

        # Set-up adaptive sampler. 2.4 is from Gelman
        tune = 2.4
        if i < 1000:
            proposed_params = np.random.multivariate_normal(current_params, np.diag(np.repeat(sigma, len(current_params))), size=1).ravel()
        elif i >= 1000 and i < 2000:
            if i == 1000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[:1000, :].T)
                print("Acceeptance rate is {0}".format(np.mean(acceptance[:1000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 2000 and i < 3000:
            if i == 2000:
                Sigma = (tune**2 / len(current_params)) * np.cov(params[1000:2000, :].T)
                print("Acceeptance rate is {0}".format(np.mean(acceptance[1000:2000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        elif i >= 3000 and i < 4000:
            if i == 3000:
                if np.mean(acceptance[2000:3000]) < 0.2:
                    tune = 2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[2000:3000, :].T)
                print("Acceeptance rate is {0}".format(np.mean(acceptance[2000:3000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel()
        else:
            if i == 4000:
                if np.mean(acceptance[3000:4000]) < 0.2:
                    tune = 1.2
                    print("Update tune")
                Sigma = (tune**2 / len(current_params)) * np.cov(params[3000:4000, :].T)
                print("Acceeptance rate is {0}".format(np.mean(acceptance[3000:4000])))
            proposed_params = np.random.multivariate_normal(current_params, Sigma, size=1).ravel() 


        prior_ll_proposed = np.sum([pp.logpdf(c) for pp, c in zip(priors, proposed_params)])
        full_loglik_proposed = full_ll(10**(proposed_params[0]), np.exp(proposed_params[1]) + 1, np.exp(proposed_params[2]), proposed_params[3], np.exp(proposed_params[4]), before_sample, mort_sample, T)
        full_loglik_proposed += prior_ll_proposed

        logr = full_loglik_proposed - full_loglik_current
        logu = np.log(np.random.rand())

        if logu < logr:
            params[i + 1, :] = proposed_params
            all_lls[i + 1] = full_loglik_proposed
            acceptance[i] = 1
        else:
            params[i + 1, :] = current_params
            all_lls[i + 1] = full_loglik_current
            acceptance[i] = 0
            
    return((params, all_lls))

