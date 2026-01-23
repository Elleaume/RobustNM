import os
import numpy as np
from pcntoolkit.normative import predict
from pcntoolkit.util.utils import create_design_matrix

def predict_nm(roi, df_features, df_covariates, set, params, model_suffix='estimate'):
    """ Make prediction based on a pre-estimated normative model and return outputs.
    
    Arguments
    ----------
        roi: string
            name of the response variable
        df_features: pandas dataframe
            response variable data
        df_covariates: pandas dataframe
            covariate data
        set: string
            name of the data split (e.g., 'te', 'AD')
        params: dict
            model parameters
        model_suffix: string
            suffix used for the model
    
    Returns
    -------
        dict with keys: 'yhat', 's2', 'Z'
    """

    roi_dir = os.path.join(params['out_dir'], roi)
    os.makedirs(roi_dir, exist_ok=True)
    os.chdir(roi_dir)

    # Save temporary input files
    cov_file = f'cov_bspline_{set}.txt'
    resp_file = f'resp_{set}.txt'

    X = create_design_matrix(df_covariates[params['cols_cov']],
                             site_ids=df_covariates['site'],
                             all_sites=params['site_ids'],
                             basis=params['basis'],
                             xmin=params['xmin'],
                             xmax=params['xmax'],
                             nknots=params['nknots'])
    y = df_features[roi].to_numpy()

    np.savetxt(cov_file, X)
    np.savetxt(resp_file, y)

    # Predict
    yhat, s2, Z = predict(
        cov_file,
        alg=params['algo'],
        respfile=resp_file,
        model_path=os.path.join(roi_dir, 'Models'),
        inputsuffix=model_suffix,
        warp=params['warp'],
        warp_reparam=params['warp'] is not None,
        outputsuffix='_' + set
    )

    # Clean .txt files only
    for f in os.listdir(roi_dir):
        if f.endswith('.txt'):
            os.remove(os.path.join(roi_dir, f))

    return {
        'yhat': yhat.flatten(),
        's2': s2.flatten(),
        'Z': Z.flatten()
    }
