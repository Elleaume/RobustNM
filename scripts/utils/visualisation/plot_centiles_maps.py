import os
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
import pickle
from matplotlib import pyplot as plt
from pcntoolkit.normative import predict, evaluate
from utils.training.nm_utils import load_2d

#externally : colors, y_lim 
#externally : compute yhat, s2?


def plot_centiles_maps(idp, covariate_range, cov_file_dummy, yhat, s2, params, sex, 
                         set = 'te', site_plot = False, colors = ['b', 'r'], suffix = 'estimate'):
    ''' Plot centiles maps of the response variable against continuous covariate for a specific sex

        Arguments
        ---------
        idp: string
            name of the response variable to plot
        covariate_range: array  
            range of the covariate to plot
        cov_file_dummy: string
            path to the dummy covariate matrix
        yhat: array
            predicted means
        s2: array
            predicted variances
        params: dict
            dictionary of parameters
        set: string
            suffix for the set to plot, default is 'te'
        colors: list
            list of colors for the centiles, default is ['r', 'r']
        suffix: string
            suffix for the model parameters, default is 'estimate'

        Returns
        -------
        fig: matplotlib figure
            figure with the centiles map

    '''
    
# Load the saved dummy matrix
    X_dummy = load_2d(cov_file_dummy)

# Extract the parameters from the model
    idp_dir = os.path.join(params['out_dir'], idp)
    X_te = load_2d(os.path.join(idp_dir, f'cov_bspline_{set}.txt'))
    # load the carriers data points 
    yhat_te = load_2d(os.path.join(idp_dir,f'yhat_{set}.txt'))
    s2_te = load_2d(os.path.join(idp_dir, f'ys2_{set}.txt'))
    y_te = load_2d(os.path.join(idp_dir, f'resp_{set}.txt'))
    # load the normative model
    with open(os.path.join(idp_dir, 'Models', f'NM_0_0_{suffix}.pkl'), 'rb') as handle:
        nm = pickle.load(handle) 
    # get the warp parameters
    W = nm.blr.warp
    warp_param = nm.blr.hyp[1:nm.blr.warp.get_n_params()+1] 
# Adjust parameters
    # first, we warp predictions for the true data and compute evaluation metrics
    med_te = W.warp_predictions(np.squeeze(yhat_te), np.squeeze(s2_te), warp_param)[0]
    med_te = med_te[:, np.newaxis]
    # then, we warp dummy predictions to create the plots
    med, pr_int = W.warp_predictions(np.squeeze(yhat), np.squeeze(s2), warp_param)
    # extract the different variance components to visualise
    beta, junk1, junk2 = nm.blr._parse_hyps(nm.blr.hyp, X_dummy)
    s2n = 1/beta # variation (aleatoric uncertainty)
    s2s = s2-s2n # modelling uncertainty (epistemic uncertainty)

# Take care of the site variable
    y_te_rescaled = y_te.copy()
    if params['site_ids'] is not None:
        for sid, site in enumerate(params['site_ids']):
            # plot the true test data points 
            n_cov = len(params['cols_cov'])
            # The np.where function is used to select the indices of the rows in the test data (X_te) that
            # belong to the current site.
            idx_te = np.where(X_te[:, sid+n_cov+1] !=0 & (X_te[:,2] == sex))[0]
            # crseate a boolean mask that selects the rows in the "dummy" data (X_dummy) that fall within the 
            # range of the X_te data points for the current site.
            idx_dummy = np.bitwise_and(X_dummy[:, 1] > X_te[idx_te, 1].min(), X_dummy[:, 1] < X_te[idx_te, 1].max())
            # then directly adjust the data
            y_te_rescaled[idx_te] = y_te[idx_te] - np.median(y_te[idx_te]) + np.median(med[idx_dummy])
        y_te = y_te_rescaled
    #else:
    #    y_te = y_te - np.median(y_te) + np.median(med)

# Plotting
    fig,ax = plt.subplots(figsize=(10,7))
    
    colors_dots = ['r', 'b', 'y', 'g']
    # Plot the dots
    idx_sex = np.where(X_te[:, 2] == sex)[0]
    if site_plot :
        #Plot dots in different colors for each site
        for sid, site in enumerate(params['site_ids']):
            idx_site = np.where((X_te[:, 2] == sex) & (X_te[:, sid+n_cov+1] == 1))[0]
            plt.scatter(X_te[idx_site,1], y_te[idx_site], s=15, color=colors_dots[sid], alpha = 0.4)
    else : 
        plt.scatter(X_te[idx_sex,1], y_te[idx_sex], s=15, color=colors[sex], alpha = 0.4)
        
    plt.plot(covariate_range, med, colors[sex])

    # Plot the centiles
    for percentiles in [[0.25,0.75], [0.05,0.95], [0.01,0.99]] :
        # fill the gaps in between the centiles
        junk, pr_int = W.warp_predictions(np.squeeze(yhat), np.squeeze(s2), warp_param, percentiles=percentiles)
        ax.fill_between(covariate_range, pr_int[:,0], pr_int[:,1], alpha = 0.1, color=colors[sex])

        # make the width of each centile proportional to the epistemic uncertainty
        junk, pr_intl = W.warp_predictions(np.squeeze(yhat), np.squeeze(s2-0.5*s2s), warp_param, percentiles=percentiles)
        junk, pr_intu = W.warp_predictions(np.squeeze(yhat), np.squeeze(s2+0.5*s2s), warp_param, percentiles=percentiles)
        ax.fill_between(covariate_range, pr_intl[:,0], pr_intu[:,0], alpha = 0.2, color=colors[sex])
        ax.fill_between(covariate_range, pr_intl[:,1], pr_intu[:,1], alpha = 0.2, color=colors[sex])

        # plot actual centile lines
        ax.plot(covariate_range, pr_int[:,0],color=colors[sex], linewidth=0.5)
        ax.plot(covariate_range, pr_int[:,1],color=colors[sex], linewidth=0.5)

    ax.set_xlabel('Covariate')
    ax.set_ylabel(idp)
    ax.set_xlim((min(covariate_range),max(covariate_range)))

    return fig, ax
