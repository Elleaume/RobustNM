import os
import numpy as np
from pcntoolkit.util.utils import create_design_matrix
from pcntoolkit.normative import estimate

def fit_nm(df_features_tr, df_covariates_tr, df_features_te, df_covariates_te, params, 
           sites_tr=None, sites_te=None, suffix='estimate'):
    """ Fit the normative modeling and save its outputs / covariates / responses files """

    roi = df_features_tr.columns[0]
    assert roi in df_features_te.columns

    assert ((sites_tr is None and sites_te is None and params['site_ids'] is None) or 
            (sites_tr is not None and sites_te is not None and params['site_ids'] is not None))

    if sites_tr is not None:
        assert (len(sites_tr) == df_features_tr.shape[0] and len(sites_te) == df_features_te.shape[0])

    roi_dir = os.path.join(params['out_dir'], roi)
    os.makedirs(roi_dir, exist_ok=True)
    os.chdir(roi_dir)

    resp_file_tr = os.path.join(roi_dir, 'resp_tr_'+ suffix +'.txt')
    y_tr = df_features_tr[roi].to_numpy()
    np.savetxt(resp_file_tr, y_tr)

    resp_file_te = os.path.join(roi_dir, 'resp_te.txt')
    if not os.path.exists(resp_file_te):
        y_te = df_features_te[roi].to_numpy()
        np.savetxt(resp_file_te, y_te)

    cov_file_tr = os.path.join(roi_dir, 'cov_bspline_tr_'+ suffix+'.txt')
    X_tr = create_design_matrix(df_covariates_tr, 
                                site_ids=sites_tr,
                                basis=params['basis'], 
                                xmin=params['xmin'], 
                                xmax=params['xmax'],
                                nknots=params['nknots'])
    np.savetxt(cov_file_tr, X_tr)

    cov_file_te = os.path.join(roi_dir, 'cov_bspline_te.txt')
    if not os.path.exists(cov_file_te):
        X_te = create_design_matrix(df_covariates_te, 
                                    site_ids=sites_te, 
                                    all_sites=params['site_ids'],
                                    basis=params['basis'], 
                                    xmin=params['xmin'], 
                                    xmax=params['xmax'],
                                    nknots=params['nknots'])
        np.savetxt(cov_file_te, X_te)

    print('Estimating the normative model...')
    estimate(cov_file_tr, resp_file_tr, testresp=resp_file_te, 
             testcov=cov_file_te, alg=params['algo'], optimizer=params['optimizer'],    
             savemodel=True, warp=params['warp'], warp_reparam=params['warp'] is not None, 
             outputsuffix=suffix, saveoutput = False)


    # Clean .txt files only
    for f in os.listdir(roi_dir):
        if f.endswith('.txt'):
            os.remove(os.path.join(roi_dir, f))

    # Only remove the folder if it's empty
    if len(os.listdir(roi_dir)) == 0:
        os.rmdir(roi_dir)

