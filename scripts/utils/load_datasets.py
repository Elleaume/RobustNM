
import os
import pandas as pd
import json

def load_dataset_splits(config, data_dir, transfer = False):
    if transfer :
        selected_datasets = config['dataset_transfer']
    else :
        selected_datasets = config['dataset_pretrain']

    datasets = selected_datasets if isinstance(selected_datasets, list) else [selected_datasets]

    train_list = []
    test_list = []
    AD_list = []
    
    for ds in datasets:
        dataset_dir = os.path.join(data_dir, ds)
        train_path = os.path.join(dataset_dir, f"splits/{ds}_train.csv")
        test_path = os.path.join(dataset_dir, f"splits/{ds}_test.csv")

        train_list.append(pd.read_csv(train_path))
        test_list.append(pd.read_csv(test_path))

        if ds != 'UKB':
            AD_path = os.path.join(dataset_dir, f"splits/{ds}_AD.csv")
            AD_list.append(pd.read_csv(AD_path))

    df_train = pd.concat(train_list, ignore_index=True)
    df_test = pd.concat(test_list, ignore_index=True)
    df_AD = pd.concat(AD_list, ignore_index=True) if AD_list else None

    # Load ROI IDs
    roi_path = os.path.join(data_dir, 'roi_ids.json')
    with open(roi_path, 'r') as f:
        roi_ids = json.load(f)

    return df_train, df_test, df_AD, roi_ids
