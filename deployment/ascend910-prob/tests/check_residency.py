"""Real-NPU component lifecycle, exact outputs and failure guards; no H3 weights."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import types

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    os.environ['H3_PROB_STAGE_RELEASE_DIR'] = str(args.output_dir / 'events')
    os.environ['H3_PROB_FINAL_NORM_CHUNK_ROWS'] = '0'
    path = Path(__file__).resolve().parents[1] / 'optimizations-768p/prob_residency.py'
    spec = importlib.util.spec_from_file_location('residency_test', path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    device = torch.device('npu', 0)
    torch.npu.set_device(device)

    class Block(torch.nn.Module):
        def __init__(self, dtype):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(64).reshape(8, 8).to(dtype))
            self.register_buffer('count', torch.arange(8, dtype=torch.int64), persistent=False)

    def pipeline_class():
        class Pipeline:
            def __init__(self):
                self.transformer = Block(torch.bfloat16).to(device)
                self.text_encoder = types.SimpleNamespace(text_model=Block(torch.float16).to(device))

            def encode_prompt(self, value):
                adapter.assert_device(self.text_encoder.text_model, device)
                return value.to(device) + self.text_encoder.text_model.weight.float().sum(), torch.arange(value.numel(), device=device)

            def diffuse(self, hidden):
                adapter.assert_device(self.transformer, device)
                if self._prob_policy == 'text':
                    adapter.assert_device(self.text_encoder.text_model, torch.device('cpu'))
                return hidden + self.transformer.weight.float().sum()

            def decode(self, value):
                adapter.assert_device(self.text_encoder.text_model, torch.device('cpu'))
                adapter.assert_device(self.transformer, torch.device('cpu') if self._prob_policy == 'full' else device)
                return value.cpu()

            def decode_to_mp4(self, value):
                return self.decode(value)

            def forward(self, value, *, external=False, outputs=1, mp4=False):
                hidden = value.to(device) + 2016 if external else self.encode_prompt(value)[0]
                decode = self.decode_to_mp4 if mp4 else self.decode
                return [decode(self.diffuse(hidden)) for _ in range(outputs)]
        return Pipeline

    records = []
    with torch.inference_mode():
        for policy in ['text', 'full']:
            os.environ['H3_PROB_STAGE_POLICY'] = policy
            cls = pipeline_class()
            adapter.patch(types.SimpleNamespace(MiniMaxH3Pipeline=cls))
            # Changing the environment after installation cannot change worker policy.
            os.environ['H3_PROB_STAGE_POLICY'] = 'full' if policy == 'text' else 'text'
            pipeline = cls()
            initial = {c + '.' + n: (str(t.dtype), t.detach().cpu().contiguous().view(torch.uint8).clone())
                       for c, m in adapter.components(pipeline).items() for n, t in adapter.tensors(m)}
            for size, external, count, mp4 in [(17, False, 1, False), (33, False, 2, True),
                                              (23, True, 2, False)]:
                value = torch.arange(size, dtype=torch.float32)
                output = pipeline.forward(value, external=external, outputs=count, mp4=mp4)
                assert pipeline._prob_policy == policy
                assert len(output) == count and all(torch.equal(x, value + 4032) for x in output)
                for component, module in adapter.components(pipeline).items():
                    for name, tensor in adapter.tensors(module):
                        dtype, bits = initial[component + '.' + name]
                        assert str(tensor.dtype) == dtype
                        assert torch.equal(tensor.detach().cpu().contiguous().view(torch.uint8), bits)
                records.append({'policy': policy, 'size': size, 'external_conditioning': external,
                                'outputs': count, 'decode_to_mp4': mp4, 'exact': True})
            lock = pipeline._prob_stage_request_lock
            lock.acquire()
            try:
                try:
                    pipeline.forward(torch.zeros(1))
                except RuntimeError as error:
                    assert 'sequential requests' in str(error)
                else:
                    raise AssertionError('Overlapping request accepted')
            finally:
                lock.release()
            pipeline._prob_original_device = torch.device('npu', 1)
            try:
                pipeline.forward(torch.zeros(1))
            except RuntimeError as error:
                assert 'original worker device' in str(error)
            else:
                raise AssertionError('Wrong worker accepted')
            pipeline._prob_original_device = device
            try:
                pipeline.forward(torch.zeros(1))
            except RuntimeError as error:
                assert 'restart worker' in str(error)
            else:
                raise AssertionError('Failed worker reused')
        os.environ['H3_PROB_STAGE_POLICY'] = 'invalid'
        try:
            adapter.patch(types.SimpleNamespace(MiniMaxH3Pipeline=pipeline_class()))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid policy accepted')
    result = {'passed': True, 'scope': 'Real single-NPU miniature pipeline; no H3 weights',
              'records': records, 'parameters_buffers_and_outputs_bitwise': True,
              'startup_policy_fixed': True, 'overlap_and_wrong_device_rejected': True,
              'failed_worker_reuse_rejected': True, 'invalid_policy_rejected': True}
    (args.output_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
