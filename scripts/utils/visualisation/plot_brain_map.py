from nilearn import datasets, plotting
import pandas as pd
import numpy as np


def plot_brain_map(data_dir, hemi, z2) :
    """ Function to plot the brain map of the normative model predictions
    Arguments
    ----------
        data_dir: string
            path to the data directory
        hemi: string
            hemisphere to plot
        z2: pandas dataframe
            dataframe with the normative model predictions
    Returns
    ------- 
        view: nilearn plotting view
            brain map of the normative model predictions
    """
    # Download and load Destrieux et al, 2010 cortical Deterministic atlas.
    # This atlas returns 76 labels per hemisphere based on sulco-gryal patterns as distributed with Freesurfer in fsaverage5 surface space.
    destrieux_atlas = datasets.fetch_atlas_surf_destrieux()
    fsaverage = datasets.fetch_surf_fsaverage()

    nl = pd.read_csv(data_dir+"/nilearn_order.csv")

    nl_ROI = nl['ROI'].to_list()
    nl_dev = pd.DataFrame(nl_ROI,columns = ['ROI'])

    # The parcellation is already loaded into memory
    cat_name = 'map_' + hemi

    nl_dev= pd.merge(nl, z2, on='ROI', how='left')
    nl_dev['counts'] = nl_dev['counts'].fillna(0)

    nl_dev = nl_dev['counts'].to_numpy()

    # 76 ROI in destrieux
    a_list = list(range(1, 76))

    atlas = destrieux_atlas[cat_name]
    parcellation = atlas

    for i, j in enumerate(a_list):
        parcellation = np.where(atlas == j, nl_dev[i], parcellation)

    # you can click around in 3D space on this visualization. Scroll in/out, move the brain around, etc. Have fun with it :) 
    if hemi == 'right' :
        view = plotting.view_surf(fsaverage.infl_right, parcellation, threshold=None, symmetric_cmap=False, cmap='plasma', bg_map=fsaverage.sulc_right)
    elif hemi == 'left' :
        view = plotting.view_surf(fsaverage.infl_left, parcellation, threshold=None, symmetric_cmap=False, cmap='plasma', bg_map=fsaverage.sulc_left)
    
    return view