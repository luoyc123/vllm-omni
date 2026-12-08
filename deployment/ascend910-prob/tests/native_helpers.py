"""References for native Attention deployment checks."""

import torch
import torch.nn.functional as functional


def compare(actual, expected):
    actual, expected = actual.float().cpu(), expected.float().cpu()
    assert torch.isfinite(actual).all(), 'Non-finite output'
    difference = actual - expected
    return {'relative_rms': float(difference.norm() / expected.norm().clamp_min(1e-12)),
            'maximum_absolute': float(difference.abs().max()), 'bitwise_equal': torch.equal(actual, expected)}


def cpu_reference(values, valid_keys, scale=None):
    query, key, value = [tensor.float().cpu() for tensor in values]
    if valid_keys == 0:
        return torch.zeros_like(query)
    return functional.scaled_dot_product_attention(query, key[..., :valid_keys, :], value[..., :valid_keys, :], scale=scale)


def reference(values, valid_keys, scale=None):
    import prob_attention
    prob_attention._FP16_COMPUTE = prob_attention._CHECK_FP16 = True
    prob_attention._DIAGNOSTICS_DIR = None
    mask = (torch.arange(values[1].shape[-2], device=values[0].device) < valid_keys).reshape(1, 1, 1, -1)
    return prob_attention.scaled_dot_product_attention(*values, attn_mask=mask, scale=scale)

