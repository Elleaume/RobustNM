import os
import numpy as np
from pcntoolkit.util.utils import create_design_matrix
from pcntoolkit.normative import predict
from pcntoolkit.normative_model.norm_utils import norm_init
import shutil 


def transfer_nm(roi, df_adapt, df_te, pretrained_model_dir, params, set_name, suffix_TL, df_AD = None, dataset = 'OASIS'):
    """ Transfer the normative model to a new site
        
            Args:
            roi (str): the roi name
            df_adapt (pd.DataFrame): the adaptation data
            df_te (pd.DataFrame): the test data
            params (dict): the dictionary containing the parameters
            set_name (str): the set name
            suffix_TL (str): the suffix for the model
            
            Returns:
            None
            """

    # Set ROI dir to save files
    roi_dir = os.path.join(params['out_dir'], roi)
    if not os.path.exists(roi_dir):
        os.makedirs(os.path.join(roi_dir), exist_ok=True)
    os.chdir(roi_dir)
    # configure and save the design matrix for the adaptation data and the test data
    X_adapt = create_design_matrix(df_adapt[params['cols_cov']], 
                                site_ids = df_adapt['site'],
                                all_sites = params['site_ids'],
                                basis = params['basis'], 
                                xmin = params['xmin'], 
                                xmax = params['xmax'],
                                nknots = params['nknots']
                                )
    cov_file_adapt = os.path.join(roi_dir, 'cov_bspline_adapt'+ set_name +'.txt')        
    np.savetxt(cov_file_adapt, X_adapt)
    
    
    cov_file_te = os.path.join(roi_dir, 'cov_bspline_te_'+ dataset +'.txt')
    if not os.path.exists(cov_file_te):
        X_te = create_design_matrix(df_te[params['cols_cov']], 
                                    site_ids = df_te['site'],
                                    all_sites = params['site_ids'],
                                    basis = params['basis'], 
                                    xmin = params['xmin'], 
                                    xmax = params['xmax'],
                                    nknots = params['nknots']
                                    )
        np.savetxt(cov_file_te, X_te)
    else : 
        X_te = np.loadtxt(cov_file_te)

    if df_AD is not None:
        cov_file_AD = os.path.join(roi_dir, 'cov_bspline_AD_'+ dataset + '.txt')
        if not os.path.exists(cov_file_AD):
            X_AD = create_design_matrix(df_AD[params['cols_cov']], 
                                            site_ids = df_AD['site'],
                                            all_sites = params['site_ids'],
                                            basis = params['basis'], 
                                            xmin = params['xmin'], 
                                            xmax = params['xmax'],
                                            nknots = params['nknots']
                                            )
            
            np.savetxt(cov_file_AD, X_AD)
        
    # save the responses for the adaptation data
    resp_file_adapt = os.path.join(roi_dir, 'resp_adapt_' + set_name + '.txt') 

    y_adapt = df_adapt[roi].to_numpy()
    np.savetxt(resp_file_adapt, y_adapt)
    
    resp_file_te = os.path.join(roi_dir, 'resp_te_'+ dataset +'.txt') 
    y_te = df_te[roi].to_numpy()
    if not os.path.exists(resp_file_te):
        np.savetxt(resp_file_te, y_te)
        
    if df_AD is not None:
        
        resp_file_AD = os.path.join(roi_dir, 'resp_AD_'+ dataset +'.txt')
        if not os.path.exists(resp_file_AD):
            y_AD = df_AD[roi].to_numpy()
            np.savetxt(resp_file_AD, y_AD)

        sitenum_file_AD = os.path.join(roi_dir, 'sitenum_AD_'+ dataset +'.txt') 
        if not os.path.exists(sitenum_file_AD):
            site_num_AD = df_AD['sitenum'].to_numpy(dtype=int)
            np.savetxt(sitenum_file_AD, site_num_AD)

    # save the site ids for the adaptation data
    sitenum_file_adapt = os.path.join(roi_dir, 'sitenum_adapt' + set_name + '.txt') 
    site_num_adapt = df_adapt['sitenum'].to_numpy(dtype=int)
    np.savetxt(sitenum_file_adapt, site_num_adapt)

    # save the site ids for the test data 
    sitenum_file_te = os.path.join(roi_dir, 'sitenum_te_'+ dataset +'.txt')
    # check if the file exists otherwise create it
    if not os.path.exists(sitenum_file_te):
        site_num_te = df_te['sitenum'].to_numpy(dtype=int)
        np.savetxt(sitenum_file_te, site_num_te)
    
    
    # Adapt the model
    print('Adapting the normative model and make predictions...')
    
    yhat_te, s2_te, Z_te = predict(cov_file_te, 
                                alg = 'blr', 
                                respfile = resp_file_te, 
                                model_path = os.path.join(pretrained_model_dir, roi,'Models'),
                                adaptrespfile = resp_file_adapt,
                                adaptcovfile = cov_file_adapt,
                                adaptvargroupfile = sitenum_file_adapt,
                                testvargroupfile = sitenum_file_te,
                                outputsuffix = set_name+ suffix_TL)
    
    if df_AD is not None:
        
        # Adapt the model
        print('Adapting the normative model and make predictions...')
        yhat_AD, s2_AD, Z_AD = predict(cov_file_AD, 
                                alg = 'blr', 
                                respfile = resp_file_AD, 
                                model_path = os.path.join(pretrained_model_dir, roi,'Models'),
                                adaptrespfile = resp_file_adapt,
                                adaptcovfile = cov_file_adapt,
                                adaptvargroupfile = sitenum_file_adapt,
                                testvargroupfile = sitenum_file_AD,
                                outputsuffix = set_name+'AD'+ suffix_TL)

    # Prepare return dict
    results = {
        'te': {
            'yhat': yhat_te.flatten(),
            's2': s2_te.flatten(),
            'Z': Z_te.flatten()
        }
    }

    # Only return AD results if df_AD was passed and used
    if df_AD is not None:
        results['AD'] = {
            'yhat': yhat_AD.flatten(),
            's2': s2_AD.flatten(),
            'Z': Z_AD.flatten()
        }

    # Remove all .txt files
    for f in os.listdir(roi_dir):
        path = os.path.join(roi_dir, f)
        if f.endswith('.txt'):
            os.remove(path)

    
    return results
