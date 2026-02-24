import numpy as np
import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import scipy.optimize as opt
import scipy.integrate as integrate
import pihm_functions as pihm
import sys
import multiprocessing as mp
import arviz

"""
Script runs all the analyses to test the effects of Ich on Chinook mortality.
"""

def load_data(year):
    """
    Load parasite intensity data for a given year
    """

    files = glob.glob("../data/{0}/*".format(year))
    sites = [os.path.basename(f).split("{0}.".format(year))[0] for f in files]

    all_data = []
    for i, f in enumerate(files):
        td = pd.read_csv(f)
        site_name = sites[i]
        td = td.assign(site = site_name)
        all_data.append(td)

    all_data_df = pd.concat(all_data) 

    # Only include the Canada fish
    all_data_df = all_data_df.query("origin == 'Canada'") 

    return(all_data_df)


def calc_WAIC(params, before_sample, mort_sample1, mort_sample2, samps=2000, fixed_b=10, fixed_a=None, mixture=False):
    """
    Calculate the WAIC for a given model
    """

    sample_params = params
    n = sample_params.shape[0]

    rand_ints = np.random.randint(0, n, size=samps)
    lls = np.empty((len(before_sample) + len(mort_sample1) + len(mort_sample2), samps))

    for i in range(samps):
        
        tp = params[rand_ints[i], :]

        # Account for the null model
        if fixed_a is None:
            a1 = 10**(tp[0])
            r1 = np.exp(tp[1])
            a2 = 10**(tp[2])
            r2 = np.exp(tp[3])
            mu0 = tp[4]
            sigma0 = np.exp(tp[5])
        else:
            a1 = 10**(fixed_a)
            r1 = np.exp(tp[0])
            a2 = 10**(fixed_a)
            r2 = np.exp(tp[1])
            mu0 = tp[2]
            sigma0 = np.exp(tp[3])

        b = fixed_b
        T1 = Ts[0]
        T2 = Ts[1] - Ts[0]
        
        if mixture is False:
            pdf0 = stats.norm.pdf(before_sample, mu0, sigma0)
            pdf1 = pihm.conditional_surv_pdf(mort_sample1, T1, a1, b, r1, mu0, sigma0)
            pdf2 = pihm.conditional_surv_nonnormal_start_pdf(mort_sample2, T2, a2, b, r2, T1, a1, b, r1, mu0, sigma0)
        else:
            phi = pihm.invlogit(tp[6])
            pdf0 = stats.norm.pdf(before_sample, mu0, sigma0)
            pdf1 = pihm.conditional_surv_pdf(mort_sample1, T1, a1, b, r1, mu0, sigma0)
            pdf2 = ((1 - phi)*pihm.conditional_surv_nonnormal_start_pdf(mort_sample2, T2, a2, b, r2, T1, a1, b, r1, mu0, sigma0)) + (phi * pihm.conditional_surv_pdf(mort_sample2 - r2*T2, T1, a1, b, r1, mu0, sigma0))

        lls[:, i] = np.r_[pdf0, pdf1, pdf2]

    lppd_pointwise = np.log(lls.mean(axis=1))
    lppd = np.sum(lppd_pointwise)
    penalty_pointwise = np.log(lls).var(axis=1)
    penalty = np.sum(penalty_pointwise)
    WAIC = -2*(lppd - penalty)
    return({'WAIC': WAIC, 'pointwise_WAIC': -2*(lppd_pointwise - penalty_pointwise)})

def extract_rhat_ess(samples, burn_in):
    """
    Get the Rhat and ess from multiple chains to test convergence
    """
    
    all_params = np.concatenate([d[burn_in:, :][np.newaxis, :, :] for d in samples], axis=0)
    inf_data = arviz.convert_to_dataset(all_params)
    rhat = arviz.rhat(inf_data)
    Rhatvals = rhat.to_array().values.ravel()
    essvals = arviz.ess(inf_data).to_array().values.ravel()
    
    return((Rhatvals, essvals))

if __name__ == '__main__':

    # Set up variables for model fitting
    intensity_vars = ["copies_per_mg_with_LOQ", "histo_schizont_per_mm3"] #["copies_per_mg_with_LOQ", "histo_schizont_per_mm3"]
    scales = [1e5, 1]
    years = [2022, 2023, 2024]
    site_names = ["eagle", "fortyukon", "fortyukon"]
    Tvals = [[15, 28], [15, 22], [15, 22]]

    # As fixed b values vary, this changes the units on a so the priors need to shift
    fixed_bvals = np.array([1, 3, 10])
    starting_a_vals = np.array([-5, -8, -30]) 
    a_vals_sds = np.array([2, 5, 5]) 

    # Number of MCMC iterations
    # NOTE: To run the model with a mixture set drop = FALSE and mixture = TRUE
    iterations = 30000
    sigma = 0.1 # MCMC initial step size
    drop = True # Drop scattered individuals with high loads in 2023. 
    mixture = False # Fit a mixture distribution
    chains = 4 # Number of MCMC chains

    # If you are fitting the mixture distribution, just fit for b = 10
    if mixture:
        b_range = [2] # 2 indicates the last b-values which is 10
    else:
        b_range = range(len(fixed_bvals))

    # Start the model fitting procedure
    for tb in [2]: #b_range:

        fixed_b = fixed_bvals[tb]
        start_a = starting_a_vals[tb]
        sd_a = a_vals_sds[tb]

        results_dict = {}

        for y in range(len(years)):

            all_data_df = load_data(years[y])

            Ts = Tvals[y]

            for i in range(len(intensity_vars)):

                print("Working on {0} and variable {1}".format(years[y], intensity_vars[i]))
                # Extract and scale data
                before_sample = all_data_df.query("site == 'pilot'").loc[:, intensity_vars[i]].values / scales[i]
                before_sample = np.log(before_sample[before_sample > 0])

                # Get estimates for priors
                mu0 = np.mean(before_sample)
                sigma0 = np.std(before_sample)

                mort_sample1 = all_data_df.query("site == 'rampart'").loc[:, intensity_vars[i]].values / scales[i]
                mort_sample1 = np.log(mort_sample1[mort_sample1 > 0])

                mort_sample2 = all_data_df.query("site == '{0}'".format(site_names[y])).loc[:, intensity_vars[i]].values / scales[i]
                mort_sample2 = np.log(mort_sample2[mort_sample2 > 0])

                # If specified, drop the outliers in 2023. 
                if years[y] == 2023 and (intensity_vars[i] == "histo_schizont_per_mm3"):
                    keep_ind = mort_sample2 <= 3

                if years[y] == 2023 and intensity_vars[i] == "copies_per_mg_with_LOQ":
                    keep_ind = mort_sample2 <= 4

                # Truncate the data in 2023 at Fort Yukon if you specify the drop option
                if intensity_vars[i] == "histo_schizont_per_mm3" and years[y] == 2023 and drop:
                    mort_sample2 = mort_sample2[keep_ind]

                if intensity_vars[i] == "copies_per_mg_with_LOQ" and years[y] == 2023 and drop:
                    mort_sample2 = mort_sample2[keep_ind]

                # Set priors based on observed data (empirical Bayes)
                r_est = (stats.scoreatpercentile(mort_sample1, 25) - stats.scoreatpercentile(before_sample, 25)) / Ts[i]
                log_r_est = np.log(r_est)

                if np.isnan(log_r_est):
                    log_r_est = -3.33 

                # Set the time steps 
                T1 = Ts[0]
                T2 = Ts[1] - Ts[0]

                # Fitting the non-mixture distribution
                if mixture is False:

                    # Set-up the priors
                    params_names = ['a1', 'r1', 'a2', 'r2', 'mu0', 'sigma0']
                    priors = [stats.norm(loc=start_a, scale=sd_a),
                              stats.norm(loc=log_r_est, scale=3),
                              stats.norm(loc=start_a, scale=sd_a),
                              stats.norm(loc=log_r_est, scale=3),
                              stats.norm(loc=mu0, scale=0.5),
                              stats.norm(loc=np.log(sigma0), scale=0.5)]

                    # Set-up three different init parameters
                    init_params = np.array([pp.mean() for pp in priors])
                    all_init_params = [init_params] + [np.array([pp.mean() + np.random.normal() for pp in priors]) for ts in range(chains - 1)]

                    # Multi-process the model fitting
                    pool = mp.Pool(processes=chains)
                    results = [pool.apply_async(pihm.fit_model_two_samples_fixed_b, 
                                               args=(before_sample, mort_sample1, 
                                                    mort_sample2, T1, T2, 
                                                    priors, iterations, 0.1,
                                                    fixed_b, all_init_params[i]))
                                            for i in range(chains)] 
                    results = [p.get() for p in results]
                    pool.close()
                    full_params, full_all_lls = zip(*results)
                    rhat_vals, ess_vals = extract_rhat_ess(full_params, 5000)


                    # Make diagnostic plots
                    fig, axes = plt.subplots(3, 2, figsize=(8, 8), sharex=True)
                    axes = axes.ravel()

                    for tp in range(len(priors)):
                        [axes[tp].plot(full_params[tk][5000:, tp], alpha=0.5) for tk in range(chains)]
                        axes[tp].set_title("{0}, {1}".format(params_names[tp], (years[y], intensity_vars[i])))
                        axes[tp].text(0.5, 0, "Rhat = {0:.3f}, ess = {1:.1f}".format(rhat_vals[tp], ess_vals[tp]), ha='center', transform=axes[tp].transAxes)
                    plt.tight_layout()
                    fig.savefig(f"../results/diagnostics/mcmc_results_combined_drop={drop}_mixture={mixture}_b={fixed_b}_year={years[y]}_{intensity_vars[i]}.pdf", bbox_inches="tight")

                    # Combine all chains together and drop warm-up samples
                    params = np.concatenate([tprms[5000:, :] for tprms, tlls in results])
                    all_lls = np.concatenate([tlls[5000:] for tprms, tlls in results])

                else:
                    # Fit the mixture mdoel
                    params_names = ['a1', 'r1', 'a2', 'r2', 'mu0', 'sigma0', 'phi']
                    priors = [stats.norm(loc=start_a, scale=5),
                              stats.norm(loc=log_r_est, scale=3),
                              stats.norm(loc=start_a / 2, scale=3), # Starting conditions matter a lot here as there is bimodality. 
                              stats.norm(loc=log_r_est, scale=3),
                              stats.norm(loc=mu0, scale=0.5),
                              stats.norm(loc=np.log(sigma0), scale=0.5),
                              stats.norm(loc=-0.8, scale=2)]

                    # Set-up three different init parameters
                    init_params = np.array([pp.mean() for pp in priors])
                    all_init_params = [init_params] + [np.array([pp.mean() + np.random.normal() for pp in priors]) for ts in range(chains - 1)]

                    # Multi-process the model fitting
                    pool = mp.Pool(processes=chains)
                    results = [pool.apply_async(pihm.fit_model_two_samples_fixed_b_mixture, 
                                               args=(before_sample, mort_sample1, 
                                                     mort_sample2, T1, T2, priors, 
                                                     iterations, 0.1,
                                                     fixed_b, all_init_params[i], 
                                                     5000))
                                            for i in range(chains)] 
                    results = [p.get() for p in results]
                    pool.close()
                    full_params, full_all_lls = zip(*results)
                    rhat_vals, ess_vals = extract_rhat_ess(full_params, 5000)

                    # Make diagnostic plots
                    fig, axes = plt.subplots(4, 2, figsize=(8, 10), sharex=True)
                    axes = axes.ravel()

                    for tp in range(len(priors)):
                        [axes[tp].plot(full_params[tk][5000:, tp], alpha=0.5) for tk in range(chains)]
                        axes[tp].set_title("{0}, {1}".format(params_names[tp], (years[y], intensity_vars[i])))
                        axes[tp].text(0.5, 0, "Rhat = {0:.3f}, ess = {1:.1f}".format(rhat_vals[tp], ess_vals[tp]), ha='center', transform=axes[tp].transAxes)

                    plt.tight_layout() 
                    fig.savefig(f"../results/diagnostics/mcmc_results_combined_drop={drop}_mixture={mixture}_b={fixed_b}_year={years[y]}_{intensity_vars[i]}.pdf", bbox_inches="tight")

                    # Combine all chains together and drop warm-up samples
                    params = np.concatenate([tprms[5000:, :] for tprms, tlls in results])
                    all_lls = np.concatenate([tlls[5000:] for tprms, tlls in results])

                    # Print parameter means if desired for tracking progress
                    # print(params[:, :].mean(axis=0))

                print("Fitting null model...")
                priors_null = [stats.norm(loc=log_r_est, scale=3),
                               stats.norm(loc=log_r_est, scale=3),
                               stats.norm(loc=mu0, scale=0.5),
                               stats.norm(loc=np.log(sigma0), scale=0.5)]

                # Set initial conditions...These need to return a non-infinite likelihood
                init_params_null = np.array([log_r_est, log_r_est, mu0, np.log(sigma0)])
                fixed_a = -1000 # Set to ensure no mortality

                # Fitting the null model
                params_null, all_lls_null = pihm.fit_model_two_samples_fixed_b_fixed_a(before_sample, mort_sample1, mort_sample2, T1, T2, priors_null, iterations, 0.1,
                                                                                       b=fixed_b, log10a=fixed_a, init_params=init_params_null)

                # Drop burn-in samples
                params_null = params_null[5000:, :]
                all_lls_null = all_lls_null[5000:]

                WAIC_full = calc_WAIC(params, before_sample, mort_sample1, mort_sample2, samps=2000, fixed_b=fixed_b, mixture=mixture)
                WAIC_null = calc_WAIC(params_null, before_sample, mort_sample1, mort_sample2, samps=2000, fixed_b=fixed_b, fixed_a=fixed_a, mixture=False)

                results_dict[(years[y], intensity_vars[i])] = ((params, params_null), all_lls, before_sample, 
                                                               mort_sample1, mort_sample2, scales[i], 
                                                               Ts, fixed_b, ["rampart", site_names[y]],
                                                               priors, (WAIC_full, WAIC_null))
                print("WAIC: {0} and variable {1}".format(years[y], intensity_vars[i]))
                print((WAIC_full, WAIC_null))


        pd.to_pickle(results_dict, "../results/mcmc_results_combined_drop={0}_mixture={1}_b={2}.pkl".format(drop, mixture, fixed_b))

