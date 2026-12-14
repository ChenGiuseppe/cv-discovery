#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np

from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import read_traj
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import split_train_val
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import write_dataframe_to_file


def preprocess_traj(data, rw_columns, val_ratio=0.2, time_shift=2):
    learn_data = data[rw_columns]
    # need to iterate over the arrays, so use np.array instead of pandas for better performance
    all_label = data['label'].to_numpy()
    all_value_a = data['value_a'].to_numpy()
    all_value_b = data['value_b'].to_numpy()
    all_weight = data['weight'].to_numpy()
    data_length = learn_data.shape[0]
    data_origin = learn_data.iloc[:data_length - time_shift]
    data_target = learn_data[time_shift:]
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
    # label of absorbing states
    label_origin = all_label[:data_length - time_shift]
    label_target = []
    value_a_origin = all_value_a[:data_length - time_shift]
    value_b_origin = all_value_b[:data_length - time_shift]
    value_a_target = []
    value_b_target = []
    for i in range(data_length - time_shift):
        label = -1
        for j in range(1, time_shift + 1):
            label = all_label[i+j]
            if label == 0 or label == 1:
                break
        label_target.append(label)
    for i in range(data_length - time_shift):
        val_a = -1
        for j in range(1, time_shift + 1):
            val_a = all_value_a[i + j]
            label = all_label[i + j]
            if label == 0:
                break
        value_a_target.append(val_a)
    for i in range(data_length - time_shift):
        val_b = -1
        for j in range(1, time_shift + 1):
            val_b = all_value_b[i + j]
            label = all_label[i + j]
            if label == 1:
                break
        value_b_target.append(val_b)
    time_lagged_data['label_origin'] = label_origin
    time_lagged_data['label_target'] = label_target
    time_lagged_data['value_a_origin'] = value_a_origin
    time_lagged_data['value_a_target'] = value_a_target
    time_lagged_data['value_b_origin'] = value_b_origin
    time_lagged_data['value_b_target'] = value_b_target
    time_lagged_data['weight'] = np.sqrt(all_weight[:data_length - time_shift] * all_weight[time_shift:])
    train_data, val_data = split_train_val(time_lagged_data, val_ratio=val_ratio)
    # if time_lagged_data['weight'].isnull().values.any():
    #     print(time_lagged_data['weight'])
    #     raise RuntimeError('Get NaN in "time_lagged_data[\'weight\']" column in preprocess_traj(). Why?')
    return time_lagged_data, train_data, val_data


def main():
    parser = argparse.ArgumentParser('Preprocess trajectories for committor using absorbing states')
    required_args = parser.add_argument_group('required named arguments')
    required_args.add_argument('--input', nargs='+', help='input trajectory CSV files', required=True)
    required_args.add_argument('--output_prefix', help='output dataset prefix', required=True)
    required_args.add_argument('--columns', type=str, nargs='+', help='CV column names', required=True)
    parser.add_argument('--stride', type=int, default=1, help='the stride of reading trajectories')
    parser.add_argument('--discard', type=int, default=0, help='discard the first N simulation steps')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='ratio of the splitting validation set')
    parser.add_argument('--time_shift', type=int, default=2, help='time-lagged frames')
    args = parser.parse_args()
    all_data = read_traj(args.input, args.columns + ['label', 'value_a', 'value_b'],
                         args.stride, args.discard)
    print('Finish file loading')
    train_val_data, train_data, val_data = \
        preprocess_traj(data=all_data, rw_columns=args.columns,
                        val_ratio=args.val_ratio,
                        time_shift=args.time_shift)
    # if train_val_data['weight'].isnull().values.any():
    #     print(train_val_data['weight'])
    #     raise RuntimeError('Get NaN in weight column in main(). Why?')
    write_dataframe_to_file(train_val_data, f'{args.output_prefix}.dat')
    write_dataframe_to_file(train_data, f'{args.output_prefix}_train.dat')
    write_dataframe_to_file(val_data, f'{args.output_prefix}_val.dat')


if __name__ == '__main__':
    main()
