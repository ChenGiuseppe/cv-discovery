#!/usr/bin/env python3
import argparse
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import write_dataframe_to_file
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import renormalize_weights
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import split_train_val
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import read_traj
import pandas as pd
import numpy as np


def make_pair_weights(weights_origin, weights_target):
    """Weight each lagged frame pair by the geometric mean of its endpoint weights."""
    origin = np.asarray(weights_origin)
    target = np.asarray(weights_target)
    if np.any(origin < 0) or np.any(target < 0):
        raise ValueError('VCN training requires non-negative endpoint weights.')
    return np.sqrt(origin * target)


def preprocess_traj(data, val_ratio=0.2, time_shift=2):
    data_length = data.shape[0]
    data_origin = data.iloc[:data_length - time_shift]
    data_target = data[time_shift:]
    new_names_origin = list()
    new_names_target = list()
    for column_name in data_origin.columns:
        new_names_origin.append(f'{column_name}_origin')
        new_names_target.append(f'{column_name}_target')
    data_origin.columns = new_names_origin
    data_target.columns = new_names_target
    data_origin.reset_index(drop=True, inplace=True)
    data_target.reset_index(drop=True, inplace=True)
    time_lagged_data = pd.concat([data_origin, data_target], axis=1)
    time_lagged_data['weight'] = make_pair_weights(
        time_lagged_data['weight_origin'],
        time_lagged_data['weight_target'],
    )
    # Optional trajectory identifiers prevent lag pairs from crossing between
    # independently sampled or independently biased trajectory ensembles.
    # Files/segments with the same identifier remain continuous.
    trajectory_id = "trajectory_id"
    origin_id = f"{trajectory_id}_origin"
    target_id = f"{trajectory_id}_target"
    if origin_id in time_lagged_data and target_id in time_lagged_data:
        same_trajectory = (
            time_lagged_data[origin_id].to_numpy()
            == time_lagged_data[target_id].to_numpy()
        )
        time_lagged_data = time_lagged_data.loc[same_trajectory].reset_index(drop=True)
    # time_lagged_data.drop('weight_target', axis=1, inplace=True)
    train_data, val_data = split_train_val(time_lagged_data, val_ratio=val_ratio)
    # Each split is renormalized independently to a mean weight of 1.
    train_data['weight'] = renormalize_weights(train_data['weight'])
    val_data['weight'] = renormalize_weights(val_data['weight'])
    return time_lagged_data, train_data, val_data


def main():
    parser = argparse.ArgumentParser('Preprocess trajectories for time-lagged learning (symmetric reweighting)')
    required_args = parser.add_argument_group('required named arguments')
    required_args.add_argument('--input', nargs='+', help='input trajectory CSV files', required=True)
    required_args.add_argument('--output_prefix', help='output dataset prefix', required=True)
    required_args.add_argument('--columns', type=str, nargs='+', help='CV column names', required=True)
    parser.add_argument('--stride', type=int, default=1, help='the stride of reading trajectories')
    parser.add_argument('--discard', type=int, default=0, help='discard the first N simulation steps')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='ratio of the splitting validation set')
    parser.add_argument('--time_shift', type=int, default=2, help='time-lagged frames')
    args = parser.parse_args()
    all_data = read_traj(args.input, args.columns, args.stride, args.discard)
    print('Finish file loading')
    train_val_data, train_data, val_data = \
        preprocess_traj(data=all_data, val_ratio=args.val_ratio, time_shift=args.time_shift)
    write_dataframe_to_file(train_val_data, f'{args.output_prefix}.dat')
    write_dataframe_to_file(train_data, f'{args.output_prefix}_train.dat')
    write_dataframe_to_file(val_data, f'{args.output_prefix}_val.dat')


if __name__ == '__main__':
    main()
