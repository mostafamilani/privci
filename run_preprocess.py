#!/usr/bin/env python3
import subprocess
import sys

# This script runs the preprocessing pipeline for all datasets in the data folder
# You can specify a different config or seed if needed

def run_preprocess(dataset, config='config/config.yaml', seed=42):
    import os
    # Ensure src is in PYTHONPATH
    src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'src'))
    env = os.environ.copy()
    env['PYTHONPATH'] = src_path + (os.pathsep + env['PYTHONPATH'] if 'PYTHONPATH' in env else '')
    cmd = [
        sys.executable, '-m', 'privci.preprocess',
        '--dataset', dataset,
        '--config', config,
        '--seed', str(seed)
    ]
    print(f"Running: {' '.join(cmd)} with PYTHONPATH={env['PYTHONPATH']}")
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"Preprocessing failed for dataset: {dataset}")
        sys.exit(result.returncode)

if __name__ == '__main__':
    # List of available datasets (subfolders in data/)
    datasets = ['adult', 'compas', 'dutch', 'german', 'law']
    # You can change this to run a subset or all at once
    # To run all at once, use 'all'
    run_preprocess('all')
