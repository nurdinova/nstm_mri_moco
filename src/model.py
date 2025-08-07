import torch
import numpy as np
from collections import OrderedDict

import torch.nn as nn
import torch.nn.functional as F
import tinycudann as tcnn
    
class MLP(nn.Module):
    def __init__(
        self,
        in_dim, hidden_dims, out_dim):
        super().__init__()
        layers = []
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, out_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.tensor):
        x = self.model(x)
        return x

class AnnealedHashEncoding(nn.Module):
    def __init__(self, input_size, encoding_config):
        super().__init__()
        self.input_mapper = tcnn.Encoding(input_size, encoding_config, dtype=torch.float32)
        self.n_output_dims = self.input_mapper.n_output_dims
        self.n_levels = encoding_config['n_levels']
        self.bands = torch.arange(self.n_levels).repeat_interleave(encoding_config['n_features_per_level'])     
        self.bands = nn.Parameter(self.bands, requires_grad=False)

    def forward(self, inputs):
        x, alpha = inputs
        coef = torch.clamp(alpha * self.n_levels - self.bands, 0.0, 1.0)
        window = 0.5 * (1 + torch.cos(torch.pi * coef + torch.pi))
        return self.input_mapper(x) * window[None]


def create_model(encoding_config, input_size, hidden_sizes, output_size):
    input_mapper = AnnealedHashEncoding(input_size, encoding_config)
    input_size = input_mapper.n_output_dims
    model = MLP(input_size, hidden_sizes, output_size)
    model = torch.nn.Sequential(input_mapper, model)
    return model

class ModelWithProcessedLatent(nn.Module):
    def __init__(self, encoder, z_mlp, core_mlp):
        super().__init__()
        self.encoder = encoder
        self.z_mlp = z_mlp
        self.core_mlp = core_mlp

    def forward(self, x, z):
        x_encoded = self.encoder(x)          
        z_processed = self.z_mlp(z)           
        x_cat = torch.cat([x_encoded, z_processed], dim=-1)
        return self.core_mlp(x_cat)
    
def create_model_latent(encoding_config, input_size, hidden_sizes, output_size, latent_dim, z_hidden_dim=32):
    input_mapper = AnnealedHashEncoding(input_size, encoding_config)
    encoded_dim = input_mapper.n_output_dims

    latent_processor = nn.Sequential(
        nn.Linear(latent_dim, z_hidden_dim),
        nn.ReLU(),
        nn.Linear(z_hidden_dim, z_hidden_dim),
        nn.ReLU()
    )
    
    model_core = MLP(encoded_dim + z_hidden_dim, hidden_sizes, output_size)
    return ModelWithProcessedLatent(input_mapper, latent_processor, model_core)
