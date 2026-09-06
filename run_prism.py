"""
Test script for PRISM on the OpenOOD benchmark.

Downloads checkpoints and datasets automatically, then evaluates PRISM on:
- CIFAR-10:  ResNet18_32x32, seeds 0,1,2
- CIFAR-100: ResNet18_32x32, seeds 0,1,2

Datasets are downloaded automatically by OpenOOD's Evaluator.

Usage:
    python run_prism.py                     # run all experiments
    python run_prism.py --id-data cifar10   # run only CIFAR-10
"""
import argparse
import os
import pickle
import sys
import traceback

import numpy as np
import pandas as pd
import torch

from openood.evaluation_api import Evaluator
from openood.evaluation_api.datasets import DATA_INFO

# Removing covariate-shifted ID datasets from OpenOOD config to avoid
# downloading/loading corruption data (e.g. CIFAR-10-C).
for _dataset_cfg in DATA_INFO.values():
    _dataset_cfg['csid'] = {'datasets': []}

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from src.prism_postprocessor import PRISMPostprocessor
from src.utils import get_experiments, load_backbone, setup_checkpoints

# Device setup
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    print('WARNING: CUDA not available, running on CPU. This will be slow.')

# Paths
DATA_ROOT = os.path.join(ROOT_DIR, 'data')
CONFIG_ROOT = os.path.join(ROOT_DIR, 'configs')
CKPT_ROOT = os.path.join(ROOT_DIR, 'results')
RESULTS_DIR = os.path.join(ROOT_DIR, 'run_results')


def run_experiment(exp, batch_size):
    """Run a single PRISM evaluation experiment."""
    id_name, seed = exp['id_name'], exp['seed']
    print(f'\n{"=" * 70}')
    print(f'[PRISM] {id_name} | seed={seed}')
    print(f'{"=" * 70}')

    net = load_backbone(exp, DEVICE)

    # A fresh postprocessor per experiment: PRISM's fitted state (subspace,
    # class means, covariance, normalisation constants) is specific to one
    # ID dataset and one checkpoint, and must never be carried over.
    postprocessor = PRISMPostprocessor()

    evaluator = Evaluator(
        net,
        id_name=id_name,
        data_root=DATA_ROOT,
        config_root=CONFIG_ROOT,
        preprocessor=None,
        # `postprocessor` is the instance actually used. `postprocessor_name` is
        # only read by OpenOOD forks that resolve a config even when an instance
        # is passed; upstream ignores it. `configs/postprocessors/prism.yml`
        # keeps that path from trying to download a config that does not exist.
        postprocessor_name='prism',
        postprocessor=postprocessor,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
    )

    # Upstream OpenOOD runs postprocessor.setup() inside Evaluator.__init__;
    # some forks defer it to prepare_everything(). Cover both.
    if not postprocessor.setup_flag and hasattr(evaluator, 'prepare_everything'):
        evaluator.prepare_everything()

    metrics = evaluator.eval_ood()
    print(metrics)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    result_file = os.path.join(RESULTS_DIR, f'{id_name}_prism_seed{seed}.pickle')
    with open(result_file, 'wb') as f:
        pickle.dump(metrics, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved to {result_file}')

    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate PRISM on OpenOOD')
    parser.add_argument('--id-data', type=str, default='all',
                        choices=['all', 'cifar10', 'cifar100'])
    parser.add_argument('--batch-size', type=int, default=200)
    args = parser.parse_args()

    if args.id_data == 'all':
        id_data_list = ['cifar10', 'cifar100']
    else:
        id_data_list = [args.id_data]

    # Download checkpoints (datasets are downloaded automatically by OpenOOD)
    print('Setting up checkpoints...')
    setup_checkpoints(id_data_list, CKPT_ROOT)

    experiments = get_experiments(id_data_list, CKPT_ROOT)

    all_results = {}
    for exp in experiments:
        key = f"{exp['id_name']}_seed{exp['seed']}"
        try:
            all_results[key] = run_experiment(exp, args.batch_size)
        except Exception as e:
            print(f'!!! Error: {key}: {e}')
            traceback.print_exc()
            all_results[key] = None

    # Summary with mean +/- std per dataset
    print(f'\n{"=" * 70}')
    print('SUMMARY')
    print(f'{"=" * 70}')

    for id_data in id_data_list:
        dataset_results = [
            v for k, v in all_results.items()
            if k.startswith(id_data + '_') and v is not None
        ]
        if not dataset_results:
            print(f'\n{id_data}: ALL FAILED')
            continue

        if len(dataset_results) > 1:
            stacked = np.stack([m.to_numpy() for m in dataset_results], axis=0)
            mean = np.mean(stacked, axis=0)
            std = np.std(stacked, axis=0)
            summary = [[u'{:.2f} ± {:.2f}'.format(mean[i, j], std[i, j])
                        for j in range(mean.shape[1])]
                       for i in range(len(mean))]
            df = pd.DataFrame(summary,
                              index=dataset_results[0].index,
                              columns=dataset_results[0].columns)
            print(f'\n{id_data} (mean ± std over {len(dataset_results)} seeds):')
            print(df)
        else:
            print(f'\n{id_data}:')
            print(dataset_results[0])


if __name__ == '__main__':
    main()
