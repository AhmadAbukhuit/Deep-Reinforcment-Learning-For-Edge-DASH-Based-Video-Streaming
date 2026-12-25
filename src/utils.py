import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinarizeActivation(torch.autograd.Function):
    """
    Custom autograd function for binarizing activations (inputs to layers).
    Forward pass: Applies strict sign function (+1 if >= 0, -1 if < 0).
    Backward pass: Clipped Straight-Through Estimator (STE) over [-1, 1].
    """
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.where(input >= 0, torch.ones_like(input), -torch.ones_like(input))

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input[input.abs() > 1] = 0
        return grad_input


def binarize_activation(input):
    return BinarizeActivation.apply(input)


class BinarizedLinear(nn.Linear):
    """
    Fully connected layer where both hidden inputs and weights are binarized to {-1, +1}
    with variance-preserving 1/sqrt(in_features) scaling and STE gradients.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(BinarizedLinear, self).__init__(in_features, out_features, bias)

    def forward(self, input):
        bin_input = binarize_activation(input)
        real_weights = self.weight
        bin_weights = torch.where(
            real_weights >= 0,
            torch.ones_like(real_weights),
            -torch.ones_like(real_weights),
        )
        weights_for_op = (bin_weights - real_weights).detach() + real_weights
        output = F.linear(bin_input, weights_for_op) / math.sqrt(self.in_features)
        if self.bias is not None:
            output = output + self.bias
        return output


class QuantizedLinearINT8(nn.Linear):
    """
    Symmetric 8-bit Quantization-Aware Training (QAT) linear layer using STE:
      - Activations: per-tensor symmetric absmax quantization to [-127, 127].
      - Weights:     per-output-channel symmetric absmax quantization to [-127, 127].
    """
    def __init__(self, in_features, out_features, bias=True):
        super(QuantizedLinearINT8, self).__init__(in_features, out_features, bias)

    def forward(self, input):
        s_a = input.detach().abs().amax().clamp(min=1e-8) / 127.0
        q_in = torch.round(torch.clamp(input / s_a, -127.0, 127.0)) * s_a
        x_for_op = (q_in - input).detach() + input

        s_w = self.weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q_w = torch.round(torch.clamp(self.weight / s_w, -127.0, 127.0)) * s_w
        w_for_op = (q_w - self.weight).detach() + self.weight

        return F.linear(x_for_op, w_for_op, self.bias)
