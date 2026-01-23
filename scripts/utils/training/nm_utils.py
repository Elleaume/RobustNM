import os
import glob
import re
import numpy as np
import pandas as pd
import shutil
import pickle
import subprocess

import pcntoolkit.dataio.fileio as fileio

#################################### FUNCTIONS ################################

def calibration_descriptives(x):
    """ Function to calculate the skewness, kurtosis, standard error of the mean, and standard error of the standard deviation of the calibration data
    Arguments
    ----------
        x: numpy array
            calibration data
    Returns
    -------
        cd: list
            skewness, standard error of skewness, kurtosis, standard error of kurtosis, standard error of the mean, standard error of the standard deviation
    """
    n = np.shape(x)[0]
    m1 = np.mean(x)
    m2 = sum((x-m1)**2)
    m3 = sum((x-m1)**3)
    m4 = sum((x-m1)**4)
    s1 = np.std(x)
    skew = n*m3/(n-1)/(n-2)/s1**3
    sdskew = np.sqrt( 6*n*(n-1) / ((n-2)*(n+1)*(n+3)) )
    kurtosis = (n*(n+1)*m4 - 3*m2**2*(n-1)) / ((n-1)*(n-2)*(n-3)*s1**4)
    sdkurtosis = np.sqrt( 4*(n**2-1) * sdskew**2 / ((n-3)*(n+5)) )
    semean = np.sqrt(np.var(x)/n)
    sesd = s1/np.sqrt(2*(n-1))
    cd = [skew, sdskew, kurtosis, sdkurtosis, semean, sesd]
    return cd

def predict_on_new_sites(blr, hyp, X, y, Xs=None, 
                         ys=None, 
                         var_groups_test=None):
    """ Function to transfer the model to a new site
    Arguments
    ----------
        blr: object
            normative model
        hyp: list
            hyperparameters of the model
        X: numpy array
            covariates of the calibration data
        y: numpy array
            calibration data
        Xs: numpy array
            covariates of the test data
        ys: numpy array
            test data
        var_groups_test: list
            list of lists with the indices of the covariates that belong to each group
    Returns
    -------
        ys: numpy array
            predictions on the test data
        s2: numpy array
            variance of the predictions on the test data
    """
    # Get predictions from old model on new data X
    ys_ref, s2_ref = blr.predict(hyp, None, None, X)

    # Subtract the predictions from true data to get the residuals
    if blr.warp is None:
        residuals = ys_ref-y
    else:
        # Calculate the residuals in warped space
        y_ref_ws = blr.warp.f(y, hyp[1:blr.warp.get_n_params()+1])
        residuals = ys_ref - y_ref_ws 
  
    residuals_mu = np.mean(residuals)
    residuals_sd = np.std(residuals)

    # Adjust the mean with the mean of the residuals
    #blr.m = blr.m-np.ones((len(blr.m)))*residuals_mu 
    #ys,s2 = blr.predict(hyp, None, None, Xs)
    if ys is None:
        if Xs is None:
            raise(ValueError, 'Either ys or Xs must be specified')
        else:
            ys, s2 = blr.predict(hyp, None, None, Xs)
            ys = ys - residuals_mu 
    else:
        if blr.warp is not None:
            y_ws = blr.warp.f(y, hyp[1:blr.warp.get_n_params()+1])
            ys = y_ws - residuals_mu 
        else:
            ys = ys - residuals_mu    
        
    # Set the deviation to the devations of the residuals
    s2 = np.ones(len(s2))*residuals_sd**2
        
    return ys, s2

def load_2d(filename):
    """ Function to load a 2D array from a file
    Arguments
    ----------
        filename: string
            name of the file
    Returns
    ------- 
        x: numpy array
            2D array
    """
    
    x = fileio.load(filename)
    if len(x.shape) == 1:
        x = x[:, np.newaxis]
    
    return x