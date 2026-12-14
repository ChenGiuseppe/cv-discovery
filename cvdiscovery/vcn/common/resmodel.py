#!/usr/bin/env python3
import torch.nn as nn
import torch
import json

activations = {
    'relu': nn.ReLU(),
    'sigmoid': nn.Sigmoid(),
    'tanh': nn.Tanh(),
    'elu': nn.ELU(),
    'linear': nn.Identity() 
}

class ResidualBlock(nn.Module):
    def __init__(self, in_features, out_features, activation='relu'):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Main path
        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            activations[activation],
            nn.Linear(out_features, out_features),
        )
        
        # Skip connection
        self.skip = nn.Identity() if in_features == out_features else \
                   nn.Linear(in_features, out_features)
        
        self.final_activation = activations[activation]

    def forward(self, x):
        return self.final_activation(self.block(x) + self.skip(x))

class Dense(nn.Module):
    def __init__(self, name, in_features, out_features, activation, bias=True, device=None, dtype=None, *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.bias = bias
        self.device = device
        self.dtype = dtype
        
        # Using ResidualBlock instead of simple Linear layer
        if activation != 'linear':
            self.sub_layers = nn.Sequential(
                ResidualBlock(self.in_features, self.out_features, self.activation)
            )
        else:
            self.sub_layers = nn.Sequential(
                nn.Linear(self.in_features, self.out_features, self.bias, self.device, self.dtype)
            )

    def forward(self, x):
        return self.sub_layers(x)

def parse_encoder_layers(json_file, num_input_features):
    encoder_layers = list()
    with open(json_file, 'r') as f_json:
        all_data = f_json.read()
        json_dict = json.loads(all_data)
        n_in = -1
        for index, layer_config in enumerate(json_dict['encoder_layers'], start=1):
            layer_name = f'encoder_layer_{index}'
            layer_type = 'Dense'
            if 'type' in layer_config:
                layer_type = layer_config['type']
            if layer_type == 'Dense':
                n_out = layer_config['units']
                activation_function = layer_config['activation_function']
                if n_in == -1:
                    n_in = num_input_features
                layer = Dense(layer_name, n_in, n_out, activation_function)
                encoder_layers.append(layer)
                # prepare next layer
                n_in = n_out
    return encoder_layers

class ResNetEncoder(nn.Module):
    def __init__(self, num_input_features=None):
        super(ResNetEncoder, self).__init__()
        self.in_features = num_input_features
        self.out_features = None
        self.model = None
        self.sig = nn.Sigmoid()

    def build_from_custom_json(self, json_file):
        if json_file is not None:
            encoder_layers = parse_encoder_layers(json_file, self.in_features)
            self.model = nn.Sequential()
            self.out_features = self.in_features
            for layer in encoder_layers:
                for sub_layer in layer.sub_layers:
                    if hasattr(sub_layer, 'out_features'):
                        self.out_features = sub_layer.out_features
                    self.model.append(sub_layer)

    def build(self, nodes_per_layer: list, activation_per_layer: list):
        self.model = nn.Sequential()
        self.out_features = self.in_features
        
        for i, (num_nodes, activation) in enumerate(zip(nodes_per_layer, activation_per_layer)):
            # Create ResidualBlock instead of simple Linear + Activation
            print(activation)
            self.model.append(
                ResidualBlock(self.out_features, num_nodes, 
                             'relu' if isinstance(activation, nn.ReLU) else
                             'sigmoid' if isinstance(activation, nn.Sigmoid) else
                             'tanh' if isinstance(activation, nn.Tanh) else
                             'elu' if isinstance(activation, nn.ELU) else 'linear')
            )
            self.out_features = num_nodes

    def forward(self, x):
        return self.sig(self.model(x))
    
    @torch.jit.export
    def forward_id(self, x):
        return self.model(x)

    def add_linear_layer_same_shape(self, w, b, device):
        layer = nn.Linear(self.out_features, self.out_features, device=device)
        layer.weight = nn.Parameter(w.type(torch.float32))
        layer.bias = nn.Parameter(b.type(torch.float32))
        self.model.append(layer)

    def dump_weights(self, output_prefix):
        # Modified to handle ResidualBlock weights
        import numpy as np
        layers_info = dict()
        index = 1
        
        for layer in self.model:
            if isinstance(layer, ResidualBlock):
                # Handle main path weights
                name = f'encoder_layer_{index}'
                # First linear layer in block
                weights1 = layer.block[0].weight.cpu().detach().numpy()
                biases1 = layer.block[0].bias.cpu().detach().numpy()
                # Second linear layer in block
                weights2 = layer.block[2].weight.cpu().detach().numpy()
                biases2 = layer.block[2].bias.cpu().detach().numpy()
                
                # Save main path weights
                weights_file1 = f'{output_prefix}_{name}_main1_weights.txt'
                biases_file1 = f'{output_prefix}_{name}_main1_biases.txt'
                weights_file2 = f'{output_prefix}_{name}_main2_weights.txt'
                biases_file2 = f'{output_prefix}_{name}_main2_biases.txt'
                
                np.savetxt(weights_file1, weights1)
                np.savetxt(biases_file1, biases1)
                np.savetxt(weights_file2, weights2)
                np.savetxt(biases_file2, biases2)
                
                # Save skip connection weights if it's not identity
                if not isinstance(layer.skip, nn.Identity):
                    skip_weights = layer.skip.weight.cpu().detach().numpy()
                    skip_biases = layer.skip.bias.cpu().detach().numpy()
                    skip_weights_file = f'{output_prefix}_{name}_skip_weights.txt'
                    skip_biases_file = f'{output_prefix}_{name}_skip_biases.txt'
                    np.savetxt(skip_weights_file, skip_weights)
                    np.savetxt(skip_biases_file, skip_biases)
                    
                layers_info[index] = {
                    'type': 'ResidualBlock',
                    'MainPath1WeightsFile': weights_file1,
                    'MainPath1BiasesFile': biases_file1,
                    'MainPath2WeightsFile': weights_file2,
                    'MainPath2BiasesFile': biases_file2,
                    'SkipWeightsFile': skip_weights_file if not isinstance(layer.skip, nn.Identity) else None,
                    'SkipBiasesFile': skip_biases_file if not isinstance(layer.skip, nn.Identity) else None,
                }
                index += 1
            elif isinstance(layer, nn.Linear):
                name = f'encoder_layer_{index}'
                weights = layer.weight.cpu().detach().numpy()
                biases = layer.bias.cpu().detach().numpy()
                weights_file = f'{output_prefix}_{name}_weights.txt'
                biases_file = f'{output_prefix}_{name}_biases.txt'
                np.savetxt(weights_file, weights)
                np.savetxt(biases_file, biases)
                layers_info[index] = {
                    'type': 'Dense',
                    'WeightsFile': weights_file,
                    'BiasesFile': biases_file,
                }
                index += 1

        with open(f'{output_prefix}_layer_info.json', 'w') as f_json:
            print(f'Save weights and biases configuration for MLCV to {f_json.name}')
            json.dump(layers_info, f_json, indent=4)

    def get_extra_state(self):
        return {'in_features': self.in_features,
                'out_features': self.out_features}

    def set_extra_state(self, state):
        if isinstance(state, dict):
            self.in_features = state['in_features']
            self.out_features = state['out_features']