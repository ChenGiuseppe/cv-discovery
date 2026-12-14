#!/usr/bin/env python3
import argparse
import torch
import pandas as pd
import numpy as np
from functools import partial

from cvdiscovery.vcn.common.custom_dataloader import MyDataLoader
from cvdiscovery.vcn.common.model import Encoder
from cvdiscovery.vcn.common.predict import predict_datasets
from cvdiscovery.vcn.common.train import train_model
from cvdiscovery.vcn.common.utils import load_trajs_to_dataset
from cvdiscovery.vcn.srvs.loss import (
    loss_srvs,
    loss_srvs_explicit_eigen,
    monitor_eigenvalues_callback,
    srvs_reversible_eig,
)


class SRVsDataset(torch.utils.data.Dataset):
    def __init__(self, data, variables, device):
        variables_origin = [f'{v}_origin' for v in variables]
        variables_target = [f'{v}_target' for v in variables]
        self.data_0 = torch.tensor(data[variables_origin].to_numpy(), dtype=torch.float32, device=device)
        self.data_t = torch.tensor(data[variables_target].to_numpy(), dtype=torch.float32, device=device)
        self.weights = torch.tensor(data[['weight']].to_numpy(), dtype=torch.float32, device=device)

    def __len__(self):
        return len(self.data_0)

    def __getitem__(self, item):
        return self.data_0[item], self.data_t[item], self.weights[item]


def save_eigenvectors(model_to_train, dataset, output_prefix, dataloader):
    loader = dataloader(dataset, batch_size=len(dataset), shuffle=False)
    with torch.no_grad():
        for data in loader:
            data_0, data_t, weights = data
            output_0 = model_to_train(data_0)
            output_t = model_to_train(data_t)
            e, v = srvs_reversible_eig(output_0, output_t, weights)
    e_pd = pd.DataFrame(e.cpu().numpy())
    v_pd = pd.DataFrame(v.cpu().numpy())
    e_pd.columns = ['eigvals']
    v_pd.columns = [f'eigvec_{i}' for i in range(v.cpu().numpy().shape[1])]
    e_pd.to_csv(output_prefix + '_eigvals.dat', index=False)
    v_pd.to_csv(output_prefix + '_eigvecs.dat', index=False)
    return e, v


def add_normalization_layer(encoder_model, dataset, dataloader, device, norm_min=-1.0, norm_max=1.0):
    loader = dataloader(dataset, batch_size=len(dataset), shuffle=False)
    with torch.no_grad():
        for data in loader:
            data_0, _, _ = data
            output_0 = encoder_model(data_0).cpu().numpy()
    # i-th column corresponds to i-th CV
    min_x = np.min(output_0, axis=0)
    max_x = np.max(output_0, axis=0)
    k = (norm_max - norm_min) / (max_x - min_x)
    b = norm_min - k * min_x
    init_w = torch.tensor(np.diag(k), device=device)
    init_b = torch.tensor(b, device=device)
    encoder_model.add_linear_layer_same_shape(init_w, init_b, device)
    return encoder_model


def main():
    parser = argparse.ArgumentParser(description='Train reweighted state-free VAMPnets (SRVs)')
    required_args = parser.add_argument_group('required named arguments')
    required_args.add_argument('--variables', type=str, nargs='+', required=True,
                               help='number of variables in the training set')
    required_args.add_argument('--train_set', nargs='+', help='training dataset(s)', required=True)
    required_args.add_argument('--val_set', nargs='+', help='validation dataset(s)', required=True)
    required_args.add_argument('--output_prefix', type=str, help='output prefix', required=True)
    parser.add_argument('--device', type=str, default='cpu',
                        help='training device, available options are \'cpu\' and \'cuda\'')
    parser.add_argument('--previous_training', default=None, help='load previous training data from a checkpoint file')
    parser.add_argument('--previous_model_only',
                        action='store_true',
                        help='only load previous model without other parameters (such as the number of epochs and the '
                             'optimizer)')
    parser.add_argument('--previous_train_set', default=None, nargs='+',
                        help='previous training dataset (for checking only)')
    parser.add_argument('--model_config', default=None,
                        help='build model from a JSON file for the first iteration')
    parser.add_argument('--epochs', default=5000, type=int, help='training epochs')
    parser.add_argument('--num_eigenfunctions', default=None, type=int,
                        help='number of leading eigenfunctions to be optimized')
    parser.add_argument('--patience', default=20, type=int, help='early stopping patience')
    parser.add_argument('--batch_size_factor', default=0.6, type=float,
                        help='a factor from 0 to 1 to determine the batch size')
    parser.add_argument('--no_normalize', action='store_true', default=False,
                        help='do not normalize the learned CVs')
    parser.add_argument('--learning_rate', default=1e-4, type=float, help='initial learning rate')
    args = parser.parse_args()
    old_checkpoint = None
    num_inputs = len(args.variables)
    model_to_train = Encoder(num_input_features=num_inputs)
    model_to_train.build_from_custom_json(args.model_config)
    if args.previous_training is not None:
        # load model from previous round
        old_checkpoint = torch.load(args.previous_training)
        model_to_train.load_state_dict(old_checkpoint['model_state_dict'])
    model_to_train.to(device=args.device)
    print(model_to_train)
    # load data
    train_set = load_trajs_to_dataset(args.train_set, SRVsDataset, variables=args.variables, device=args.device)
    val_set = load_trajs_to_dataset(args.val_set, SRVsDataset, variables=args.variables, device=args.device)
    # use a more efficient custom dataloader for CPU training
    if args.device == 'cpu':
        dataloader = MyDataLoader
    else:
        # dataloader = torch.utils.data.DataLoader
        dataloader = MyDataLoader
    # determine the loss function
    if args.num_eigenfunctions is None or args.num_eigenfunctions == model_to_train.out_features:
        monitor_eigenvalues = partial(
            monitor_eigenvalues_callback, num_eigenfunctions=model_to_train.out_features,
            dataloader=dataloader)
        loss_to_use = loss_srvs
    else:
        monitor_eigenvalues = partial(
            monitor_eigenvalues_callback, num_eigenfunctions=args.num_eigenfunctions,
            dataloader=dataloader)
        loss_to_use = partial(loss_srvs_explicit_eigen, num_eigenfunctions=args.num_eigenfunctions)
    best_encoder_model = train_model(
        model_to_train=model_to_train, output_prefix=args.output_prefix,
        train_set=train_set, val_set=val_set, loss_function=loss_to_use, patience=args.patience,
        epochs=args.epochs, batch_size_factor=args.batch_size_factor, old_checkpoint=old_checkpoint,
        epoch_metrics_callback=monitor_eigenvalues, dataloader=dataloader,
        load_old_model_only=args.previous_model_only)
    eigenvalues, eigenvectors = save_eigenvectors(
        model_to_train=best_encoder_model, dataset=train_set,
        output_prefix=args.output_prefix, dataloader=dataloader)
    # add the eigenvectors as the last layer
    best_encoder_model.add_linear_layer_same_shape(eigenvectors, torch.zeros_like(eigenvalues), device=args.device)
    if args.no_normalize is False:
        # add a normalization layer
        best_encoder_model = add_normalization_layer(
            encoder_model=best_encoder_model, dataset=train_set, dataloader=dataloader, device=args.device)
    print('Updated model:')
    print(best_encoder_model)
    model_name = f'{args.output_prefix}_best_encoder_model.pt'
    torch.jit.script(best_encoder_model).save(model_name)
    best_encoder_model.dump_weights(args.output_prefix)
    # encoded all previous datasets
    if args.previous_train_set is not None:
        # the datasets have renamed variables
        variables_origin = [f'{v}_origin' for v in args.variables]
        if len(args.previous_train_set) > 0:
            predict_datasets(
                files=args.previous_train_set, variables=variables_origin,
                model=best_encoder_model, output_prefix=args.output_prefix,
                device=args.device)
    else:
        variables_origin = [f'{v}_origin' for v in args.variables]
        predict_datasets(
            files=args.train_set, variables=variables_origin,
            model=best_encoder_model, output_prefix=args.output_prefix,
            device=args.device)
