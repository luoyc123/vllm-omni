"""Optional small CPU FP32 reference from real MLP up/gate activations."""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F


def _error(actual, expected):
    difference = actual - expected
    return {'relative_rms': float(difference.square().mean().sqrt()
                                  / expected.square().mean().sqrt().clamp_min(1e-12)),
            'max_abs_error': float(difference.abs().max())}


def validate_mlp_up(source, weight, bias, output, prefix, directory):
    flat = source.reshape(-1, source.shape[-1])
    actual_flat = output.reshape(-1, output.shape[-1])
    # Preserve strided endpoints and avoid copying the full sequence to CPU.
    source_sample = torch.cat([flat[:4].cpu(), flat[-4:].cpu()]).float()
    actual = torch.cat([actual_flat[:4].cpu(), actual_flat[-4:].cpu()]).float()
    reference = F.linear(source_sample, weight.cpu().float(), None if bias is None else bias.cpu().float())
    actual_gate, actual_up = actual.chunk(2, dim=-1)
    reference_gate, reference_up = reference.chunk(2, dim=-1)
    stages = {'projection': _error(actual, reference),
              'gate': _error(actual_gate, reference_gate),
              'up': _error(actual_up, reference_up),
              'activation_in_fp32': _error(F.silu(actual_gate) * actual_up,
                                          F.silu(reference_gate) * reference_up)}
    passed = all(row['relative_rms'] < 0.02 for row in stages.values())
    record = {'pid': os.getpid(), 'prefix': prefix, 'rows': len(source_sample),
              'input_shape': list(source.shape), 'weight_shape': list(weight.shape),
              'registered_weight_dtype': str(weight.dtype), 'output_dtype': str(output.dtype),
              'stages': stages, 'passed': passed,
              'scope': 'Eight sampled real input rows, CPU FP32 reference; not full-tensor or video-quality validation.'}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'mlp-up-reference-{os.getpid()}.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    if not passed:
        raise FloatingPointError('ProB MLP up/gate CPU FP32 reference exceeded 2% relative RMS: ' + prefix)


def validate_mlp_down(source, weight, bias, output, prefix, directory):
    return validate_row_projection(source, weight, bias, output, prefix, directory,
                                   stem='mlp-down', context='ProB MLP down')


def validate_row_projection(source, weight, bias, output, prefix, directory, *, stem, context):
    flat = source.reshape(-1, source.shape[-1])
    actual_flat = output.reshape(-1, output.shape[-1])
    source_sample = torch.cat([flat[:4].cpu(), flat[-4:].cpu()]).float()
    actual = torch.cat([actual_flat[:4].cpu(), actual_flat[-4:].cpu()]).float()
    reference = F.linear(source_sample, weight.cpu().float(), None if bias is None else bias.cpu().float())
    error = _error(actual, reference)
    passed = bool(torch.isfinite(actual).all()) and error['relative_rms'] < 0.02
    record = {'pid': os.getpid(), 'prefix': prefix, 'rows': len(source_sample),
              'input_shape': list(source.shape), 'weight_shape': list(weight.shape),
              'input_absmax': float(source_sample.abs().max()),
              'registered_weight_dtype': str(weight.dtype), 'output_dtype': str(output.dtype),
              'error_vs_cpu_fp32': error, 'passed': passed,
              'scope': 'Eight sampled real rows of local partial projection before all-reduce; not global-output or video-quality equivalence.'}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{stem}-reference-{os.getpid()}.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    if not passed:
        raise FloatingPointError(context + ' reference exceeded 2% relative RMS: ' + prefix)
