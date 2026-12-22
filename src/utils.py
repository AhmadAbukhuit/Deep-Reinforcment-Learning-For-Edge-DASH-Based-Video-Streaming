import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class BinarizeActivation(torch.autograd.Function):
    """
    Custom autograd function for binarizing activations (inputs to layers).
    Forward pass: Applies sign function to get +1 or -1.
    Backward pass: Straight-Through Estimator (STE). Passes gradient through
                   unchanged if input was in range [-1, 1], otherwise 0 (clipping).
    """
    @staticmethod
    def forward(ctx, input):
        # Save input for backward pass check
        ctx.save_for_backward(input)
        # Apply strict binary sign function: +1 if >=0, -1 if <0
        return torch.where(input >= 0, torch.ones_like(input), -torch.ones_like(input))

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        # STE with clipping: only pass gradient if input was between -1 and 1
        grad_input = grad_output.clone()
        grad_input[input.abs() > 1] = 0
        return grad_input

def binarize_activation(input):
    return BinarizeActivation.apply(input)


class BinarizedLinear(nn.Linear):
    """
    A fully connected layer where weights and inputs are binarized.
    Inherits from nn.Linear, so it has self.weight and self.bias.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(BinarizedLinear, self).__init__(in_features, out_features, bias)

    def forward(self, input):
        # Binarize the input activations using STE
        # (We often skip binarizing the very first input layer of the network, 
        # but intermediate layers must have binarized inputs)
        bin_input = binarize_activation(input)

        # Binarize the weights using STE trick in-place during forward pass
        # Save real weights
        real_weights = self.weight

        # Binarize weights strictly to {+1, -1}
        bin_weights = torch.where(real_weights >= 0, torch.ones_like(real_weights), -torch.ones_like(real_weights))

        # --- THE STE TRICK FOR WEIGHTS ---
        # In forward pass, we use bin_weights.
        # In backward pass, PyTorch will compute gradients w.r.t 'weights_for_op'.
        # Because of .detach(), the gradient of (bin_weights - real_weights) is 0.
        # So gradient passes straight through to 'real_weights'.
        weights_for_op = (bin_weights - real_weights).detach() + real_weights

        # Scale binary dot product to preserve unit activation variance across stacked layers
        output = F.linear(bin_input, weights_for_op) / math.sqrt(self.in_features)
        if self.bias is not None:
            output = output + self.bias

        return output