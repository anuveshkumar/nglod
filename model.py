from collections import OrderedDict
import numpy as np
import torch.nn as nn
import torch

# 500000 points sampled at every epoch, batch size of 512
# No positional encoding is used
h = 128  # for all lod
hidden_layer = 1  # for all lod
feature_dim_svo = 32  # initialized with gaussian prior sigma = 0.01


class FCBlock(nn.Module):
    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features,
                 outermost_linear=False, nonlinearity='relu', weight_init=None):

        super().__init__()
        self.first_layer_init = None
        nls_and_inits = {'relu': (nn.ReLU(inplace=True), init_weights_normal, None)}

        nl, nl_weight_init, first_layer_init = nls_and_inits[nonlinearity]
        if weight_init is not None:
            self.weight_init = weight_init
        else:
            self.weight_init = nl_weight_init
        self.net = []
        self.net.append(nn.Sequential(
            BatchLinear(in_features, hidden_features), nl
        ))
        for i in range(num_hidden_layers):
            self.net.append(nn.Sequential(
                BatchLinear(hidden_features, hidden_features), nl
            ))
        if outermost_linear:
            self.net.append(nn.Sequential(
                BatchLinear(hidden_features, out_features)
            ))
        else:
            self.net.append(nn.Sequential(
                BatchLinear(hidden_features, out_features), nl
            ))
        self.net = nn.Sequential(*self.net)
        if self.weight_init is not None:
            self.net.apply(self.weight_init)
        if first_layer_init is not None:
            self.net[0].apply(first_layer_init)

    def forward(self, coords):
        output = self.net(coords)
        return output


class BatchLinear(nn.Linear):
    '''A linear meta-layer that can deal with batched weight matrices and biases, as for instance output by a
    hypernetwork.'''
    __doc__ = nn.Linear.__doc__

    def forward(self, input, params=None):
        if params is None:
            params = OrderedDict(self.named_parameters())
        bias = params.get('bias', None)
        weight = params['weight']
        output = input.matmul(weight.permute(*[i for i in range(len(weight.shape) - 2)], -1, -2))
        output += bias.unsqueeze(-2)
        return output


def init_weights_normal(m):
    if type(m) == BatchLinear or type(m) == nn.Linear:
        if hasattr(m, 'weight'):
            nn.init.kaiming_normal_(m.weight, a=0.0, nonlinearity='relu', mode='fan_in')



if __name__ == "__main__":
    model = FCBlock(in_features=3 + feature_dim_svo, out_features=1, num_hidden_layers=1,
                                                hidden_features=128,
                                                outermost_linear=True, nonlinearity='relu')
    state_dict = torch.load("deploy/5_sdf_net.pth")
    torch.save(torch.load("deploy/5_sdf_net.pth")['params'], 'lod_5.pth')

    # model.load_state_dict(torch.load("deploy/sdf_lod_0.pth"))

