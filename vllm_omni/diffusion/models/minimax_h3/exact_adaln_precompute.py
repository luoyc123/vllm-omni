# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in request-local exact AdaLN preparation, before DLO hooks are constructed.

Move only projection *ownership* outside the registered module tree. The
controller retains the original CPU/mmap tensors and temporarily stages one
original Linear at a time; all 50 step inputs keep their original M dimension.
"""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from threading import Lock

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks


def _sync_device(device):
    if device.type in ("npu", "cuda"):
        torch.accelerator.synchronize()


def _parameter_manifest(component):
    return [
        [i, name, list(p.shape), str(p.dtype), list(p.stride()), p.numel() * p.element_size()]
        for i, block in enumerate(component.blocks)
        for name, p in block.named_parameters()
    ]


class PreparedAdaln(nn.Module):
    def __init__(self, source, controller, layer):
        super().__init__()
        self.expand_ratio = source.expand_ratio
        self.modality_num = source.modality_num
        self.hidden_size = source.hidden_size
        self.layer = layer
        # A plain Python controller, never a registered nn.Module or buffer.
        object.__setattr__(self, "_controller", controller)

    def forward(self, t_emb):
        value = self._controller.lookup(self.layer, t_emb)
        value = value.view(t_emb.shape[0] * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(value.chunk(self.expand_ratio, dim=-1))


class ExactAdalnPrecompute:
    def __init__(self, component, *, tensor_transforms=None, digest=None):
        if digest is None:
            from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest

            digest = tensor_digest
        self.digest = digest
        self.component = component
        self.cpu_group = None
        self.lookup_hits = 0
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        before_manifest = _parameter_manifest(component)
        self.sources = [block.adaln_proj for block in component.blocks]
        self.host_parameters = []
        self.host_versions = []
        for source in self.sources:
            if (
                module_hooks._global_forward_pre_hooks
                or module_hooks._global_forward_hooks
                or any(child._forward_hooks or child._forward_pre_hooks for child in source.modules())
            ):
                raise RuntimeError("Exact AdaLN cannot remove module hooks")
            pairs = list(source.named_parameters())
            if any(value.device.type != "cpu" for _, value in pairs):
                raise RuntimeError("Install exact AdaLN after mmap realization, while weights are CPU")
            if any(id(value) in (tensor_transforms or {}) for _, value in pairs):
                raise RuntimeError("Exact AdaLN prototype does not support deferred weight transforms")
            if list(source.named_buffers()):
                raise RuntimeError("Exact AdaLN prototype expects a buffer-free projection")
            # Retain the actual CPU tensor storage, including mmap ownership.
            masters = [(parameter, parameter.detach()) for _, parameter in pairs]
            self.host_parameters.append(masters)
            self.host_versions.append([value._version for _, value in masters])
        self.active = False
        self._state = "idle"
        self._owner = None
        self._state_lock = Lock()
        self.outputs = {}
        self.prepared_bytes = 0
        self.reuse_setting = os.environ.get("H3_EXACT_ADALN_REUSE", "0")
        if self.reuse_setting not in ("0", "1"):
            raise ValueError("H3_EXACT_ADALN_REUSE must be exactly 0 or 1")
        self.saved_request = None  # One exact time plan; at most ~0.9 GiB/NPU.
        self.cache_backend = str(getattr(component.od_config, "cache_backend", "none") or "none").lower()
        self.reused = False
        self.replacements = [PreparedAdaln(s, self, i) for i, s in enumerate(self.sources)]
        for block, replacement in zip(component.blocks, self.replacements):
            block.adaln_proj = replacement
        self._installed = True
        after_manifest = _parameter_manifest(component)
        self.manifest_sha256 = hashlib.sha256(json.dumps(after_manifest, separators=(",", ":")).encode()).hexdigest()
        layer_bytes = [sum(row[-1] for row in after_manifest if row[0] == i) for i in range(len(component.blocks))]
        before_bytes = sum(row[-1] for row in before_manifest)
        after_bytes = sum(row[-1] for row in after_manifest)
        print(
            "H3_EXACT_ADALN_INSTALL "
            + json.dumps(
                dict(
                    rank=self.rank,
                    layers=len(self.sources),
                    before_bytes=before_bytes,
                    after_bytes=after_bytes,
                    excluded_bytes=before_bytes - after_bytes,
                    layer_bytes_min=min(layer_bytes),
                    layer_bytes_max=max(layer_bytes),
                    manifest_sha256=self.manifest_sha256,
                )
            ),
            flush=True,
        )

    @torch.inference_mode()
    def prepare(self, plans, *, device, _owner=None):
        if torch.is_autocast_enabled(device.type) or torch.compiler.is_compiling():
            raise RuntimeError("Exact AdaLN prototype requires eager execution without autocast")
        with self._state_lock:
            if _owner is not None and self._state == "planning" and self._owner is _owner:
                pass
            elif _owner is None and self._state == "idle":
                self._owner = object()
            else:
                raise RuntimeError("Exact AdaLN prototype supports one serial request only")
            self._state = "preparing"
        self.outputs = {}
        self.prepared_bytes = 0
        self.lookup_hits = 0
        self.reused = False
        started = time.perf_counter()
        try:
            # Preserve runtime time_embedder and each step's original shape.
            embeddings = [self.component.time_embedder(plan.to(device)) for plan in plans]
            keys = [self.digest(embedding) for embedding in embeddings]
            for masters, versions in zip(self.host_parameters, self.host_versions):
                if [value._version for _, value in masters] != versions:
                    raise RuntimeError("AdaLN CPU master changed; restart without optimization")
            signature = (self.manifest_sha256, str(device), tuple(keys))
            if self.reuse_setting == "1" and self.saved_request is not None and self.saved_request[0] == signature:
                self.outputs = self.saved_request[1]
                self.prepared_bytes = self.saved_request[2]
                self.reused = True
            else:
                for key in keys:
                    self.outputs.setdefault(key, [None] * len(self.sources))
                for layer, (source, masters, versions) in enumerate(
                    zip(self.sources, self.host_parameters, self.host_versions)
                ):
                    try:
                        for parameter, host in masters:
                            parameter.data = host.to(device=device, non_blocking=False)
                        for key, embedding in zip(keys, embeddings):
                            if self.outputs[key][layer] is not None:
                                continue
                            # Preserve original M, BF16 cast and Linear call.
                            value = source.linear(F.silu(embedding).to(torch.bfloat16))[0]
                            self.outputs[key][layer] = value.detach()
                            self.prepared_bytes += value.numel() * value.element_size()
                    finally:
                        for parameter, host in masters:
                            parameter.data = host
            _sync_device(device)
            if self.reuse_setting == "1" and not self.reused:
                self.saved_request = (signature, self.outputs, self.prepared_bytes)
            self.active = True
            self.prepare_s = time.perf_counter() - started
            self.unique_keys = len(self.outputs)
            self.plan_ms = [int(embedding.shape[0]) for embedding in embeddings]
            with self._state_lock:
                self._state = "active"
        except BaseException:
            self.outputs = {}
            self.prepared_bytes = 0
            self.active = False
            with self._state_lock:
                self._state = "failed" if _owner is not None else "idle"
                if _owner is None:
                    self._owner = None
            raise

    def lookup(self, layer, embedding):
        cache = self.component.adaln_cache
        if (
            not self.active
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or torch.is_autocast_enabled(embedding.device.type)
            or cache._input is None
            or cache._input() is not embedding
            or cache._key is None
        ):
            raise RuntimeError("Exact AdaLN inactive/missing input; never fall back to excluded weights")
        row = self.outputs.get(cache._key)
        if row is None or row[layer] is None:
            raise RuntimeError("Exact AdaLN actual embedding is outside precomputed request")
        value = row[layer]
        if value.device != embedding.device or value.dtype is not torch.bfloat16:
            raise RuntimeError("Exact AdaLN output device/dtype mismatch")
        if value.shape[0] != embedding.shape[0]:
            raise RuntimeError("Exact AdaLN output M mismatch")
        self.lookup_hits += 1
        return value

    def release(self, *, owner=None):
        # Must be called after the denoise stream has completed. The pipeline
        # integration synchronizes once at the existing stage boundary.
        with self._state_lock:
            if owner is not None and self._owner is not owner:
                return
            self.outputs = {}
            self.prepared_bytes = 0
            self.active = False
            self._state = "idle"
            self._owner = None

    def uninstall(self):
        """Called by DLO disable/rollback after pending device work is drained."""
        if not self._installed:
            return
        if any(
            block.adaln_proj is not replacement for block, replacement in zip(self.component.blocks, self.replacements)
        ):
            raise RuntimeError("Cannot restore AdaLN modules after unexpected external replacement")
        for block, source, masters in zip(self.component.blocks, self.sources, self.host_parameters):
            for parameter, host in masters:
                parameter.data = host
            block.adaln_proj = source
        self.release()
        self.saved_request = None
        self._installed = False
        if getattr(self.component, "_exact_adaln_precompute", None) is self:
            delattr(self.component, "_exact_adaln_precompute")

    @contextmanager
    def request(
        self,
        *,
        task,
        positive,
        sigmas_video,
        sigmas_audio,
        device,
        video_edit,
        audio_edit,
        imgvid_cond_timestep,
        audio_ref_cond_timestep,
    ):
        # Reject reentry BEFORE plan allocation or CPU-group rendezvous. Only
        # this request's owner may release its state after an error.
        with self._state_lock:
            if self._state != "idle":
                raise RuntimeError("Exact AdaLN request already active/preparing")
            owner = object()
            self._owner = owner
            self._state = "planning"
        prepare_error = None
        try:
            if (
                task != "t2va"
                or len(sigmas_video) != 51
                or len(sigmas_audio) != 51
                or video_edit is not None
                or audio_edit is not None
            ):
                raise RuntimeError("Exact AdaLN prototype only accepts T2VA, 50 steps, no edit")
            plans = []
            # Match the existing branch's full timestep semantics.
            for sv, sa in zip(sigmas_video[:-1], sigmas_audio[:-1]):
                tv, ta = 1.0 - sv, 1.0 - sa
                timesteps = torch.empty(positive.seq_len, dtype=torch.float32, device=device)
                positive.fill_timesteps(
                    timesteps,
                    t_video=tv,
                    t_audio=ta,
                    imgvid_cond_timestep=max(tv, float(imgvid_cond_timestep)),
                    audio_ref_cond_timestep=max(ta, float(audio_ref_cond_timestep)),
                )
                plans.append(torch.unique(timesteps, sorted=True))
            self.prepare(plans, device=device, _owner=owner)
        except Exception as exc:
            prepare_error = repr(exc)
        statuses = [dict(error=prepare_error, manifest=self.manifest_sha256)]
        try:
            if self.cpu_group is not None:
                statuses = [None] * torch.distributed.get_world_size(self.cpu_group)
                with torch.inference_mode(False):
                    torch.distributed.all_gather_object(
                        statuses, dict(error=prepare_error, manifest=self.manifest_sha256), group=self.cpu_group
                    )
        except BaseException:
            self.release(owner=owner)
            raise
        if any(item["error"] for item in statuses) or len({item["manifest"] for item in statuses}) != 1:
            self.release(owner=owner)
            raise RuntimeError(f"Exact AdaLN preparation rejected across ranks: {statuses}")
        print(
            "H3_EXACT_ADALN_PREPARED "
            + json.dumps(
                dict(
                    rank=self.rank,
                    unique_keys=self.unique_keys,
                    Ms=self.plan_ms,
                    prepared_bytes=self.prepared_bytes,
                    prepare_s=self.prepare_s,
                    reused=self.reused,
                )
            ),
            flush=True,
        )
        completed = False
        sync_completed = False
        try:
            yield
            completed = True
        finally:
            try:
                _sync_device(device)
                sync_completed = True
            finally:
                print(
                    "H3_EXACT_ADALN_FINISH "
                    + json.dumps(
                        dict(
                            rank=self.rank,
                            completed=completed,
                            sync_completed=sync_completed,
                            lookup_hits=self.lookup_hits,
                            expected_lookups=50 * len(self.sources),
                            skipped_lookups=50 * len(self.sources) - self.lookup_hits,
                            cache_backend=self.cache_backend,
                        )
                    ),
                    flush=True,
                )
                self.release(owner=owner)


def install_exact_adaln_candidate(pipeline, backend):
    """Integration point: after DLO host realization, before hook installation."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    from vllm_omni.platforms import current_omni_platform

    component = pipeline.transformer
    config = component.od_config
    may_compile = not config.enforce_eager and current_omni_platform.supports_torch_inductor()
    if (
        may_compile
        or get_tensor_model_parallel_world_size() != 1
        or getattr(config, "quantization_config", None) is not None
        or getattr(pipeline, "_fasth3", None) is not None
    ):
        raise RuntimeError("Exact AdaLN requires eager native BF16 DiT TP1, no quantization/adapter")
    if not component.adaln_cache.max_bytes:
        raise RuntimeError("Exact AdaLN requires original prepare(t_emb) exact digest")
    if len(component.blocks) != 50:
        raise RuntimeError("Exact AdaLN prototype expects 50 main DiT blocks")
    if backend._resident_blocks or backend.config.dlo_resident_layers:
        raise RuntimeError("First exact AdaLN experiment excludes partial resident combinations")
    plan = getattr(backend, "host_weight_plan", None)
    if plan is not None and plan.backing_kind != "checkpoint_mmap":
        raise RuntimeError("Exact AdaLN prototype supports ordinary CPU or checkpoint mmap masters only")
    if getattr(component, "_frozen_adaln_sidecar", False) or component.adaln_cache.sidecar is not None:
        raise RuntimeError("Do not combine exact request precompute with the older sidecar candidate")
    if hasattr(component, "_exact_adaln_precompute"):
        raise RuntimeError("Exact AdaLN already installed")
    # Cache-DiT skips entire block forwards. A skipped block does not consume
    # AdaLN; every executed block still looks up its exact timestep embedding.
    # Keep other denoise cache implementations excluded until their call order
    # is verified against the request-local lookup contract.
    if str(config.cache_backend or "none").lower() not in ("none", "cache_dit"):
        raise RuntimeError("Exact AdaLN supports only no cache or Cache-DiT")
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    cpu_group = get_sp_group().cpu_group
    if cpu_group is None:
        raise RuntimeError("Exact AdaLN requires existing SP CPU group for request readiness agreement")
    controller = ExactAdalnPrecompute(component, tensor_transforms=backend._mmap_transforms_by_tensor_id)
    controller.cpu_group = cpu_group
    object.__setattr__(component, "_exact_adaln_precompute", controller)
    return controller
