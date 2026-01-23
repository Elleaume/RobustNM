import os
import numpy as np
import pandas as pd
from pcntoolkit.normative import  evaluate
from pcntoolkit.util.utils import compute_MSLL
from utils.training.nm_utils import calibration_descriptives, load_2d


def evaluate_nm(roi, y_true_te, yhat_te, s2_te, y_true_tr, nm, all_sites=None, sites_te=None, sites_tr=None, site_map=None):
    """
    Evaluate the model on the test set.

    Args:
        roi (str): ROI name
        y_true_te (np.array): true test values (data space)
        yhat_te (np.array): predicted test values (latent)
        s2_te (np.array): predictive test variance (latent)
        y_true_tr (np.array): training target values (data space)
        nm: the trained normative model
        sites_te (array-like): site indices for the test set
        all_sites (list): site names
        sites_tr (array-like): site indices for the training set

    Returns:
        pd.DataFrame with evaluation metrics
    """
    y_true_te = np.squeeze(y_true_te)
    yhat_te = np.squeeze(yhat_te)
    s2_te = np.squeeze(s2_te)
    y_true_tr = np.squeeze(y_true_tr)

    warp_param = nm.blr.hyp[1:nm.blr.warp.get_n_params()+1]
    W = nm.blr.warp

    warp_y_true_te = W.f(y_true_te, warp_param).reshape(-1, 1)
    warp_y_true_tr = W.f(y_true_tr, warp_param).reshape(-1, 1)

    yhat_te = yhat_te.reshape(-1, 1)
    s2_te = s2_te.reshape(-1, 1)

    if all_sites is None:
        warp_y_tr_mean = np.mean(warp_y_true_tr, axis=0).reshape(1, -1)
        warp_y_tr_std = np.std(warp_y_true_tr, axis=0).reshape(1, -1)

        metrics = evaluate(
            warp_y_true_te,
            yhat_te,
            s2_te,
            mY=warp_y_tr_mean,
            sY=warp_y_tr_std,
            metrics=['MSLL', 'SMSE', 'Rho', 'EXPV']
        )

        return pd.DataFrame([[
            roi,
            metrics['MSLL'][0],
            metrics['SMSE'][0],
            metrics['EXPV'][0],
            metrics['Rho'][0]
        ]], columns=['ROI', 'MSLL', 'SMSE', 'EV', 'Rho'])

    else:
        blr_metrics = pd.DataFrame(columns=['ROI', 'Site', 'MSLL', 'SMSE', 'EV', 'Rho'])
        for s_name in all_sites:
            s_idx = site_map[s_name]
            # Create a mask for the test and training data
            mask_te = np.array(sites_te) == s_idx
            mask_tr = np.array(sites_tr) == s_idx
            if not np.any(mask_te) or not np.any(mask_tr):
                continue

            warp_y_true_tr_site = W.f(y_true_tr[mask_tr], warp_param).reshape(-1, 1)
            warp_y_tr_mean = np.mean(warp_y_true_tr_site, axis=0).reshape(1, -1)
            warp_y_tr_std = np.std(warp_y_true_tr_site, axis=0).reshape(1, -1)

            m = evaluate(
                warp_y_true_te[mask_te],
                yhat_te[mask_te],
                s2_te[mask_te],
                mY=warp_y_tr_mean,
                sY=warp_y_tr_std,
                metrics=['MSLL', 'SMSE', 'Rho', 'EXPV']
            )

            blr_metrics.loc[len(blr_metrics)] = [
                roi,
                s_name,
                m['MSLL'][0],
                m['SMSE'][0],
                m['EXPV'][0],
                m['Rho'][0]
            ]

        return blr_metrics


# def evaluate_nm(roi, y_true_te, yhat_te, s2_te, y_true_tr, nm, sites=None, all_sites=None):
#     """
#     Evaluate the model on the test set.

#     Args:
#         roi (str): ROI name
#         y_true_te (np.array): true test values (data space)
#         yhat_te (np.array): predicted test values (latent)
#         s2_te (np.array): predictive test variance (latent)
#         y_true_tr (np.array): training target values (data space)
#         nm: the trained normative model
#         sites (list): site indices (optional)
#         all_sites (list): site names (optional)
#     Returns:
#         pd.DataFrame with evaluation metrics.
#     """
    
#     # Ensure inputs are clean 1D arrays
#     y_true_te = np.squeeze(y_true_te)
#     yhat_te = np.squeeze(yhat_te)
#     s2_te = np.squeeze(s2_te)
#     y_true_tr = np.squeeze(y_true_tr)

#     warp_param = nm.blr.hyp[1:nm.blr.warp.get_n_params()+1] 
#     W = nm.blr.warp

#     # Warp test and train true values
#     warp_y_true_te = W.f(y_true_te, warp_param).reshape(-1, 1)
#     warp_y_true_tr = W.f(y_true_tr, warp_param).reshape(-1, 1)

#     # warp_yhat_te = W.f(yhat_te.squeeze(),  warp_param).reshape(-1, 1)
    
#     # Compute training mean and variance in latent space
#     warp_y_tr_mean = np.mean(warp_y_true_tr, axis=0).reshape(1, -1)
#     warp_y_tr_std = np.std(warp_y_true_tr, axis=0).reshape(1, -1)

#     # Reshape predictions
#     yhat_te = yhat_te.reshape(-1, 1)
#     s2_te = s2_te.reshape(-1, 1)

#     y_true_te = y_true_te.reshape(-1, 1)

#     if sites is None:
#         blr_metrics = pd.DataFrame(columns=['ROI', 'MSLL', 'SMSE', 'EV', 'Rho'])

#         # Compute other metrics in data space
#         metrics = evaluate(warp_y_true_te, yhat_te, s2_te, mY = warp_y_tr_mean, sY = warp_y_tr_std, metrics=['MSLL', 'SMSE', 'Rho', 'EXPV'])

#         blr_metrics.loc[len(blr_metrics)] = [
#             roi, 
#             metrics['MSLL'][0], 
#             metrics['SMSE'][0], 
#             metrics['EXPV'][0], 
#             metrics['Rho'][0]
#         ]
        
#     else:
#         blr_metrics = pd.DataFrame(columns=['ROI', 'Site', 'MSLL', 'SMSE', 'EV', 'Rho'])
        
#         for s_idx, s_name in enumerate(all_sites):
#             mask = np.array(sites) == s_idx
#             if not np.any(mask):
#                 continue
#             m = evaluate(
#                 warp_y_true_te[mask],
#                 yhat_te[mask],
#                 s2_te[mask],
#                 mY=warp_y_tr_mean,
#                 sY=warp_y_tr_std,
#                 metrics=['MSLL', 'SMSE', 'Rho', 'EXPV']
#             )
#             blr_metrics.loc[len(blr_metrics)] = [
#                 roi, 
#                 s_name,
#                 m['MSLL'][0], 
#                 m['SMSE'][0], 
#                 m['EXPV'][0], 
#                 m['Rho'][0]
#             ]


#     return blr_metrics

