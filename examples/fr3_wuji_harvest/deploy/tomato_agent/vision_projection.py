"""GPU projection of the independent, already packed Qwen3-VL video patches."""

import torch
from torch import nn
from torch.nn import functional as F


class PackedPatchProjection(nn.Module):
    def __init__(self, convolution):
        super().__init__()
        # Retain the original Parameters, names, dtype and bias.
        self.weight = convolution.weight
        self.bias = convolution.bias
        self.stride = convolution.stride

    def forward(self, patches):
        if patches.ndim == 5 and patches.shape[1:] == self.weight.shape[1:]:
            # Each row contains exactly one kernel footprint, in C,T,H,W order.
            projected = F.linear(patches.flatten(1), self.weight.flatten(1), self.bias)
            return projected[:, :, None, None, None]
        return F.conv3d(patches, self.weight, self.bias, stride=self.stride)


def use_packed_patch_projection(model):
    visual = getattr(getattr(model, "model", None), "visual", None)
    embedding = getattr(visual, "patch_embed", None)
    conv = getattr(embedding, "proj", None)
    if (
        type(conv) is not nn.Conv3d
        or conv.weight.device.type != "cuda"
        or conv.weight.dtype != torch.bfloat16
        or conv.groups != 1
        or conv.stride != conv.kernel_size
        or conv.padding != (0, 0, 0)
        or conv.dilation != (1, 1, 1)
        or conv.padding_mode != "zeros"
        or hasattr(conv, "_hf_hook")
        or conv._forward_hooks
        or conv._forward_pre_hooks
    ):
        return False
    embedding.proj = PackedPatchProjection(conv).train(conv.training)
    return True
