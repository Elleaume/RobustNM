import os
import json

#TODO change results dir

def setup_paths_and_config(config_path, result_dir_name = 'results_cleaning', root_dir=None, transfer=False):
    if root_dir is None:
        root_dir = os.path.dirname(os.getcwd())

    data_dir = os.path.join(root_dir, 'data')

    result_dir = os.path.join(root_dir, result_dir_name)

    with open(config_path, 'r') as f:
        config = json.load(f)

    if transfer : 
        selected_datasets = config['dataset_transfer']
        pretrain_datasets = config['dataset_pretrain']
        if isinstance(pretrain_datasets, list):
            pretrain_dataset_name = '_'.join(pretrain_datasets)
        else:
            pretrain_dataset_name = pretrain_datasets
    else :
        selected_datasets = config['dataset_pretrain']

    if isinstance(selected_datasets, list):
        dataset_name = '_'.join(selected_datasets)
    else:
        dataset_name = selected_datasets
            
    sampling = config['sampling']

    if sampling != 'None':    
        seeds_range = config['seeds_range_details']
        seeds = list(range(seeds_range['start'], seeds_range['end'], seeds_range['step']))

        sampling_range = config['sampling_range_details']
        samplings = list(range(sampling_range['start'], sampling_range['end'], sampling_range['step']))

        out_dir = os.path.join(result_dir, f"{config['out_dir_prefix']}_{dataset_name}_{sampling}")

    else:
        seeds = None
        samplings = None
        out_dir = os.path.join(result_dir, f"{config['out_dir_prefix']}_{dataset_name}")

    if config["transfer"]:
        pretrained_model_dir = os.path.join(result_dir, f"{config['out_dir_pretrain']}_{pretrain_dataset_name}")
        return config, data_dir, result_dir, out_dir, seeds, samplings, pretrained_model_dir
    
    else:
        return config, data_dir, result_dir, out_dir, seeds, samplings
