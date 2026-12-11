"""Guarded versioned Attention kernels sharing the retained input/output runtime."""
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from . import native_operator


BUILDERS = {
    'query64_split': ('build_query64.py', '3a56fac795'),
    'row_native_transpose_tree_offsets': ('build_rowmax.py', '8b7f0ef6a1'),
    'postmax_vector_broadcast': ('build_optimized.py', '20eb7482c6'),
}


class NativeAttention(native_operator.NativeAttention):
    def __init__(self, heads, queries, keys, valid_keys=None):
        self.closed = True
        if torch.npu.get_soc_version() != 103:
            raise ValueError('Requires original910 SoC103')
        variant = os.environ.get('H3_PROB_NATIVE_ROWMAX', 'off')
        if variant not in BUILDERS:
            raise ValueError('A validated Attention variant is required')
        filename, revision = BUILDERS[variant]
        path = Path(__file__).with_name(filename)
        builder_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if not builder_hash.startswith(revision):
            raise RuntimeError('Attention builder source identity mismatch')
        spec = importlib.util.spec_from_file_location('prob_attention_' + variant, path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        self.config = builder.configuration(heads, queries, keys, keys if valid_keys is None else valid_keys)
        self.device = torch.npu.current_device()
        self.direct_store = None
        self.calls = 0
        started = time.time()
        began = time.perf_counter()
        native_operator.extension()
        self.preparation = {'extension_prepare_seconds': time.perf_counter() - began}
        directory = Path(os.environ.get('H3_PROB_ROWMAX_CACHE',
                                        str(native_operator.ROOT / 'runtime/optimized-attention')))
        cache = directory / 'build'
        cache.mkdir(parents=True, exist_ok=True)
        metadata_path = cache / 'kernel_meta' / (self.config['name'] + '.json')
        self.preparation['metadata_present_before_lock'] = metadata_path.exists()
        began = time.perf_counter()
        with (cache / (self.config['name'] + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.preparation['compile_lock_wait_seconds'] = time.perf_counter() - began
            self.preparation['compiled_in_this_process'] = not metadata_path.exists()
            self.preparation['compile_seconds'] = 0.
            if not metadata_path.exists():
                began = time.perf_counter()
                with (cache / (self.config['name'] + '.log')).open('w') as stream:
                    subprocess.run([sys.executable, str(path), '--heads', str(heads),
                                    '--queries', str(queries), '--keys', str(keys),
                                    '--valid-keys', str(self.config['valid_keys'])], cwd=cache,
                                   stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
                self.preparation['compile_seconds'] = time.perf_counter() - began
        began = time.perf_counter()
        self.metadata = json.loads(metadata_path.read_text())
        blob = metadata_path.with_suffix('.o').read_bytes()
        self.binary = ctypes.create_string_buffer(blob)
        self.stub = ctypes.create_string_buffer(self.metadata['kernelName'].encode())
        self.runtime = ctypes.CDLL('/usr/local/Ascend/cann-9.1.0/lib64/libruntime.so')
        self.runtime.rtDevBinaryRegister.argtypes = [ctypes.POINTER(native_operator.Binary),
                                                   ctypes.POINTER(ctypes.c_void_p)]
        self.runtime.rtFunctionRegister.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                                  ctypes.c_void_p, ctypes.c_uint32]
        self.runtime.rtDevBinaryUnRegister.argtypes = [ctypes.c_void_p]
        self.handle = ctypes.c_void_p()
        descriptor = native_operator.Binary(0x43554245, 0, ctypes.cast(self.binary, ctypes.c_void_p), len(blob))
        self.check(self.runtime.rtDevBinaryRegister, ctypes.byref(descriptor), ctypes.byref(self.handle))
        try:
            self.check(self.runtime.rtFunctionRegister, self.handle, ctypes.cast(self.stub, ctypes.c_void_p),
                       self.metadata['kernelName'].encode(), ctypes.cast(self.stub, ctypes.c_void_p), 0)
        except Exception:
            self.check(self.runtime.rtDevBinaryUnRegister, self.handle)
            raise
        self.closed = False
        self.preparation['binary_load_register_seconds'] = time.perf_counter() - began
        self.evidence = {
            'pid': os.getpid(), 'rank': os.environ.get('RANK'), 'device': self.device,
            'variant': variant, 'config': self.config, 'kernel_name': self.metadata['kernelName'],
            'kernel_sha256': hashlib.sha256(blob).hexdigest(), 'builder_sha256': builder_hash,
            'checks_retained': True, 'calls': 0, 'started_at_unix': started,
            'preparation': self.preparation,
        }
        self.record()

    def record(self):
        directory = os.environ.get('H3_PROB_ROWMAX_EVIDENCE_DIR')
        if directory:
            path = Path(directory)
            path.mkdir(parents=True, exist_ok=True)
            target = path / f'kernel-{os.getpid()}-{self.config["name"]}.json'
            temporary = target.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(self.evidence, indent=2) + '\n')
            temporary.replace(target)

    def __call__(self, *args, **kwargs):
        output = super().__call__(*args, **kwargs)
        self.calls += 1
        if self.calls % 50 == 0:
            self.evidence['calls'] = self.calls
            self.record()
        return output

    def close(self):
        if not self.closed:
            self.evidence['calls'] = self.calls
            self.record()
        super().close()
