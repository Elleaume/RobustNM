import os
import pandas as pd
from utils.training.evaluate_nm import evaluate_nm

def compute_blr_metrics(set, suffix, roi_ids, file_name, params, sites, all_sites) :
    """ Compute the evaluation metrics for the Bayesian linear regression model
        
        Args:
        set (str): the set name
        suffix (str): the suffix for the model
        roi_ids (list): the list of ROI ids
        file_name (str): the file name
        params (dict): the dictionary containing the parameters
        sites (list): the list of sites
        all_sites (list): the list of all sites
        
        Returns:
        None
        """
    
    # create a dataset summarizing the evaluation parameters and saving it in outputs folder
    blr_metrics = pd.DataFrame(columns = ['ROI', 'NLL',  'MSLL', 'EV', 'SMSE', 'RMSE', 'Rho', 'pRho'])  
    blr_sites_metrics = pd.DataFrame(columns = ['ROI', 'site', 'NLL',  'MSLL', 'EV', 'SMSE', 'RMSE', 'Rho', 'pRho'])  
     
    for idp_num, idp in enumerate(roi_ids): 
        blr_sites_metrics_temp, blr_metrics_temp = evaluate_nm(idp, params, all_sites, set = set, 
                                                                sites = sites, suffix = suffix)
        # Overall results
        blr_metrics = pd.concat([blr_metrics, blr_metrics_temp])
        # Per site results
        blr_sites_metrics = pd.concat([blr_sites_metrics, blr_sites_metrics_temp])

    blr_sites_metrics.to_csv(os.path.join(params['out_dir'],'outputs', 'blr_site_metrics_' + file_name + '.csv'))
    blr_metrics.to_csv(os.path.join(params['out_dir'],'outputs', 'blr_metrics_' + file_name + '.csv'))

def sites_lists(df) :
    """ Extract the site indices for each site
        
        Args:
        df (pd.DataFrame): the dataframe containing the data
        
        Returns:
        sites_te (list): the list of site indices
        """
        
    # Extract unique site names from the 'site' column
    site_names = df['site'].unique()

    # Create a dictionary to store the site indices
    site_indices = {}

    # Loop through each site name and get the corresponding indices
    for site in site_names:
        site_idx = df.reset_index().index[df['site'] == site].tolist()
        site_indices[site] = site_idx

    # Save the site indices into a single list
    sites_te = [site_indices[site] for site in site_names]

    site_names = df['site'].unique()
    return sites_te