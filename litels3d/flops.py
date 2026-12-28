"""Multiply-accumulate count of a network, as reported in the paper (Section III-I).

Forward hooks add up the multiply-accumulates of every convolution, transposed convolution and linear layer.
A transposed convolution is counted on its input voxels. Normalization, activation, pooling and interpolation
layers are not counted, and neither are the matrix products inside attention layers.
"""
import torch
import torch.nn as nn


def count_gmacs(net, x):
    """Giga multiply-accumulates of one forward pass of `net` on the tensor `x`."""
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Linear):
            total[0] += out.numel() * m.in_features
        elif isinstance(m, nn.modules.conv._ConvTransposeNd):
            total[0] += inp[0].numel() * (m.out_channels // m.groups) * m.weight.shape[2:].numel()
        else:
            total[0] += out.numel() * (m.in_channels // m.groups) * m.weight.shape[2:].numel()

    handles = [m.register_forward_hook(hook) for m in net.modules()
               if isinstance(m, (nn.Linear, nn.modules.conv._ConvNd, nn.modules.conv._ConvTransposeNd))]
    was_training = net.training
    try:
        with torch.no_grad():
            net.eval()(x)
    finally:
        for h in handles:
            h.remove()
        net.train(was_training)
    return total[0] / 1e9
