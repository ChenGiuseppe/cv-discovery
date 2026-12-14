#!/usr/bin/env python3
import pandas as pd


def load_trajs_to_dataset(traj_filenames: list[str], dataset_reader, **kwargs):
    traj_list = [pd.read_parquet(traj_filename) for traj_filename in traj_filenames]
    all_traj = pd.concat(traj_list, axis=0)
    return dataset_reader(data=all_traj, **kwargs)
