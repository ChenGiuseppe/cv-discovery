#!/usr/bin/env python3
import argparse
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import write_dataframe_to_file
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import split_train_val
from cvdiscovery.vcn.preprocess_traj.preprocess_traj_general import read_traj
import pandas as pd
import numpy as np
from cvdiscovery.vcn.preprocess_traj.preprocess_time_lag import preprocess_traj

def main():
    parser = argparse.ArgumentParser('Preprocess trajectories for committor using restraints')
    required_args = parser.add_argument_group('required named arguments')
    required_args.add_argument('--input', nargs='+', help='input trajectory CSV files', required=True)
    required_args.add_argument('--output_prefix', help='output dataset prefix', required=True)
    required_args.add_argument('--columns', type=str, nargs='+', help='CV column names', required=True)
    parser.add_argument('--stride', type=int, default=1, help='the stride of reading trajectories')
    parser.add_argument('--discard', type=int, default=0, help='discard the first N simulation steps')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='ratio of the splitting validation set')
    parser.add_argument('--time_shift', type=int, default=2, help='time-lagged frames')
    args = parser.parse_args()
    all_data = read_traj(args.input, args.columns + ['Ka', 'Kb', 'center'],
                         args.stride, args.discard)
    train_val_data, train_data, val_data = \
        preprocess_traj(data=all_data, val_ratio=args.val_ratio, time_shift=args.time_shift)
    write_dataframe_to_file(train_val_data, f'{args.output_prefix}.dat')
    write_dataframe_to_file(train_data, f'{args.output_prefix}_train.dat')
    write_dataframe_to_file(val_data, f'{args.output_prefix}_val.dat')


if __name__ == '__main__':
    main()
