# SPDX-License-Identifier: Apache-2.0
"""One-time GGUF repacking followed by Humming fused low-bit dense GEMM.

Humming loads packed integer weights and performs conversion inside its Tensor
Core kernel. Forward execution never materializes a dense floating-point weight.
Activations remain FP16/BF16; no activation quantization is introduced here.
"""

import importlib.metadata
import json
import os

import numpy as np
import torch
from packaging.version import Version

from .gguf_repack import FORMATS, repack_gguf, repack_gguf_to_q4, repack_gguf_to_sym, unpack_bits

MIN_HUMMING_VERSION = "0.1.18"
SUPPORTED_QUANT_TYPES = frozenset(FORMATS)

# Weight repacking does not change with the two K tile sizes. These are the
# original GGUF shapes and quantizations checked against the dense BF16 kernel.
_K64_PROJECTIONS = {
    (384, 2304): (8, 12, 13, 14),
    (1024, 2304): (8, 12, 13, 14),
    (2304, 3072): (8, 13, 14),
    (3072, 2304): (8, 12, 13, 14, 18),
}


def _cast_metadata(values: np.ndarray, dtype: torch.dtype, name: str) -> torch.Tensor:
    """Reject metadata range loss before creating device tensors."""
    if np.any(np.abs(values) > torch.finfo(dtype).max):
        raise ValueError(f"GGUF {name} metadata overflows {dtype}")
    converted = torch.from_numpy(values).to(dtype=dtype)
    if name == "weight_scale" and np.any(
        (values != 0) & (converted.float().numpy() == 0)
    ):
        raise ValueError(
            f"GGUF weight_scale metadata underflows {dtype}; "
            "use a dtype with sufficient scale range, such as bfloat16"
        )
    return converted


def humming_available() -> bool:
    """Check the optional dependency without importing CUDA code on CPU."""
    try:
        version = importlib.metadata.version("humming-kernels")
    except importlib.metadata.PackageNotFoundError:
        return False
    return Version(version) >= Version(MIN_HUMMING_VERSION)


_INT8_QUANT_KERNEL = None
_FP8_QUANT_KERNEL = None


def quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe per-row dynamic symmetric FP8-E4M3 quantization [M, K] -> (fp8 [M, K], f32 [M, 1])."""
    global _FP8_QUANT_KERNEL
    M, K = x.shape
    dev = x.device
    if M == 0:
        return torch.empty((0, K), dtype=torch.float8_e4m3fn, device=dev), torch.empty((0, 1), dtype=torch.float32, device=dev)
    if x.is_cuda and K <= 8192:
        import triton
        import triton.language as tl

        if _FP8_QUANT_KERNEL is None:
            @triton.jit
            def _q_fp8_row_kernel(X, OUT, SCALE, stride_x, K_DIM, BLOCK_K: tl.constexpr):
                row = tl.program_id(0)
                offs = tl.arange(0, BLOCK_K)
                mask = offs < K_DIM
                xv = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(xv), axis=0)
                sc = tl.maximum(amax * (1.0 / 448.0), 1.0e-8)
                inv = 1.0 / sc
                q = tl.minimum(tl.maximum(xv * inv, -448.0), 448.0).to(tl.float8e4nv)
                tl.store(OUT + row * K_DIM + offs, q, mask=mask)
                tl.store(SCALE + row, sc)

            _FP8_QUANT_KERNEL = _q_fp8_row_kernel

        xc = x if x.stride(-1) == 1 else x.contiguous()
        out = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        scale = torch.empty((M, 1), dtype=torch.float32, device=dev)
        bk = triton.next_power_of_2(K)
        _FP8_QUANT_KERNEL[(M,)](
            xc, out, scale, xc.stride(0), K, BLOCK_K=bk, num_warps=4 if bk <= 2048 else 8
        )
        return out, scale
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) * (1.0 / 448.0)).clamp_min(1.0e-8)
    out = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return out, scale


def _reconstruct_packed_f32(packed) -> np.ndarray:
    """Reconstruct exact FP32 dense matrix [N, K] from a PackedGGUF payload."""
    codes = unpack_bits(packed.weight, packed.bits).astype(np.float32)
    n_rows, k_cols = packed.shape
    gs = packed.group_size
    codes = codes.reshape(n_rows, k_cols // gs, gs)
    scales = packed.scales[:, :, None]
    if packed.zero_points is not None:
        w = (codes - packed.zero_points[:, :, None]) * scales
    else:
        w = (codes - float(1 << (packed.bits - 1))) * scales
    return w.reshape(n_rows, k_cols)


def quantize_int8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-graph-safe per-row dynamic symmetric INT8 quantization [M, K] -> (int8 [M, K], f32 [M, 1])."""
    global _INT8_QUANT_KERNEL
    M, K = x.shape
    dev = x.device
    if M == 0:
        return torch.empty((0, K), dtype=torch.int8, device=dev), torch.empty((0, 1), dtype=torch.float32, device=dev)
    if x.is_cuda and K <= 4096:
        import triton
        import triton.language as tl

        if _INT8_QUANT_KERNEL is None:
            try:
                from triton.language.extra.cuda import libdevice as _ld
            except Exception:
                from triton.language.extra import libdevice as _ld

            @triton.jit
            def _q_i8_row_kernel(X, OUT, SCALE, stride_x, K_DIM, BLOCK_K: tl.constexpr):
                row = tl.program_id(0)
                offs = tl.arange(0, BLOCK_K)
                mask = offs < K_DIM
                xv = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(xv), axis=0)
                sc = tl.maximum(amax * (1.0 / 127.0), 1.0e-8)
                inv = 1.0 / sc
                q = tl.minimum(tl.maximum(_ld.rint(xv * inv), -127.0), 127.0).to(tl.int8)
                tl.store(OUT + row * K_DIM + offs, q, mask=mask)
                tl.store(SCALE + row, sc)

            _INT8_QUANT_KERNEL = _q_i8_row_kernel

        xc = x if x.stride(-1) == 1 else x.contiguous()
        out = torch.empty((M, K), dtype=torch.int8, device=dev)
        scale = torch.empty((M, 1), dtype=torch.float32, device=dev)
        bk = triton.next_power_of_2(K)
        _INT8_QUANT_KERNEL[(M,)](
            xc, out, scale, xc.stride(0), K, BLOCK_K=bk, num_warps=4 if bk <= 2048 else 8
        )
        return out, scale
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)).clamp_min(1.0e-8)
    out = torch.round(xf / scale).clamp(-127.0, 127.0).to(torch.int8)
    return out, scale


class GGUFHummingLinear(torch.nn.Module):
    """Prepared Humming GEMM state, registered for device and memory accounting.

    Construct through :func:`prepare_gguf_humming`. Every matrix has independent
    Stream-K locks, including matrices in the same merged vLLM layer.
    """

    dondon_m_decode_tuning = None
    two_row_tuning = None
    four_row_tuning = None

    def __init__(self, layer_config, tensors, *, shape, dtype, compute_config, decode_tuning=None,
                 two_row_tuning=None, four_row_tuning=None, a_quant: str | None = None,
                 hadamard_block_size: int = 0, fp8_weight_col: torch.Tensor | None = None,
                 fp8_weight_scale: torch.Tensor | None = None, fp8_min_m: int = 0):
        super().__init__()
        from vllm.utils.humming import create_humming_locks, humming_forward

        self.layer_config = layer_config
        self.shape = shape
        self.dtype = dtype
        self.compute_config = compute_config
        self.decode_tuning = decode_tuning
        self.two_row_tuning = two_row_tuning
        self.four_row_tuning = four_row_tuning
        self.a_quant = a_quant
        self.hadamard_block_size = int(hadamard_block_size or 0)
        self.fp8_min_m = int(fp8_min_m or 0)
        self._humming_forward = humming_forward
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor)
        if fp8_weight_col is not None and fp8_weight_scale is not None:
            self.register_buffer("fp8_weight_col", fp8_weight_col)
            self.register_buffer("fp8_weight_scale", fp8_weight_scale)
        self.register_buffer(
            "locks", create_humming_locks(tensors["weight"].device), persistent=False
        )

    def forward(
        self, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.shape[0]), dtype=self.dtype)
        tuning = self.decode_tuning if x.numel() == self.shape[1] else None
        if (getattr(self, "dondon_m_decode_tuning", None) and x.numel() == self.shape[1]
                and x.dtype == self.dtype and x.is_contiguous()):
            tuning = self.dondon_m_decode_tuning
        if self.two_row_tuning and x.numel() == self.shape[1] * 2:
            tuning = self.two_row_tuning
        elif self.four_row_tuning and x.numel() == self.shape[1] * 4:
            tuning = self.four_row_tuning
        x2d = x.reshape(-1, x.shape[-1])
        fp8_min_m = getattr(self, "fp8_min_m", 0)
        if fp8_min_m > 0 and x2d.shape[0] >= fp8_min_m and hasattr(self, "fp8_weight_col"):
            w_col = self.fp8_weight_col
            if w_col.dtype == torch.int8:
                if x2d.shape[0] > 16:
                    xq, xs = quantize_int8_rowwise(x2d)
                    out_f32 = torch._int_mm(xq, w_col).to(torch.float32)
                    out_f32.mul_(xs)
                    out_f32.mul_(self.fp8_weight_scale)
                    output = out_f32.to(self.dtype)
                    output = output[..., : self.shape[0]].reshape(*x.shape[:-1], self.shape[0])
                    if bias is not None:
                        output = output + bias
                    return output
            else:
                xq, xs = quantize_fp8_rowwise(x2d)
                output = torch._scaled_mm(
                    xq, w_col, scale_a=xs, scale_b=self.fp8_weight_scale, out_dtype=self.dtype
                )
                output = output[..., : self.shape[0]].reshape(*x.shape[:-1], self.shape[0])
                if bias is not None:
                    output = output + bias
                return output
        a_q = getattr(self, "a_quant", None)
        hbs = getattr(self, "hadamard_block_size", 0) or None
        if a_q == "int8":
            xq, xs = quantize_int8_rowwise(x2d)
            output = self._humming_forward(
                self.layer_config,
                inputs=xq,
                input_scale=xs,
                weight=self.weight,
                weight_scale=self.weight_scale,
                zero_point=None,
                locks=self.locks,
                compute_config=self.compute_config,
                tuning_config=tuning,
            )
        elif a_q in ("humming_int8_tok", "humming_int8_grp", "humming_fp8_tok", "humming_fp8_grp"):
            # Let Humming's native fused CUDA `may_process_input` perform dynamic token/group quant
            # (and optional fused Walsh-Hadamard transform) across Ampere, Hopper, and Blackwell!
            output = self._humming_forward(
                self.layer_config,
                inputs=x2d,
                weight=self.weight,
                weight_scale=self.weight_scale,
                zero_point=None,
                locks=self.locks,
                compute_config=self.compute_config,
                tuning_config=tuning,
                hadamard_block_size=hbs,
            )
        else:
            output = self._humming_forward(
                self.layer_config,
                inputs=x2d,
                weight=self.weight,
                weight_scale=self.weight_scale,
                zero_point=getattr(self, "zero_point", None),
                locks=self.locks,
                compute_config=self.compute_config,
                tuning_config=tuning,
                hadamard_block_size=hbs,
            )
        # Humming's output epilogue requires N to be a multiple of eight.
        # Preparation adds zero rows when needed; expose only the GGUF rows.
        output = output[..., : self.shape[0]].reshape(*x.shape[:-1], self.shape[0])
        if bias is not None:
            output = output + bias
        return output


def _inkling_q8_decode_tuning(config, policy, weight_shape, ggml_type, dtype, device, tokens=1):
    """Select the deterministic K64 schedule for the qualified Inkling projection and row count."""
    if dtype != torch.bfloat16 or not policy["use_batch_invariant"] or torch.cuda.device_count() != 1:
        return None
    name = torch.cuda.get_device_name(device)
    is_3090 = name == "NVIDIA GeForce RTX 3090"
    from ..inkling.projection_streams import PRO_6000
    measured_iq4 = name in ("NVIDIA GeForce RTX 5090", PRO_6000)
    if not (is_3090 or measured_iq4) and name not in ("NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5080"):
        return None
    shape = tuple(weight_shape)
    from vllm.config import get_current_vllm_config_or_none
    serving = get_current_vllm_config_or_none()
    if (serving is None or serving.speculative_config is not None
            or serving.parallel_config.world_size_across_dp != 1 or serving.scheduler_config.max_num_seqs != tokens
            or getattr(serving.model_config.hf_config, "model_type", None) != "inkling2_loop"):
        return None
    from ..inkling import pro_udq2, udq2_5090
    mixed_sms = None
    if pro_udq2.supported(serving, name, 1):
        mixed_sms = pro_udq2.ATTENTION_SMS.get((ggml_type, *shape))
        if mixed_sms is None:
            return None
    elif udq2_5090.supported(serving, name, 1, include_dondon_xs=True):
        mixed_sms = udq2_5090.ATTENTION_SMS.get((ggml_type, *shape))
        if mixed_sms is None:
            return None
    is_5080_b2 = tokens == 2 and name == "NVIDIA GeForce RTX 5080"
    if is_5080_b2:
        from ..inkling.projection_streams import supports_5080_b2
        if not supports_5080_b2(serving, name, 1):
            return None
        specs = {(384, 2304): (8, (8, 12, 13, 14)), (1024, 2304): (16, (8, 12, 13, 14)),
                 (2304, 3072): (36, (8, 13, 14)), (3072, 2304): (48, (8, 12, 13, 14, 18))}
        sms, qtypes = specs.get(shape, (None, ()))
        if ggml_type not in qtypes:
            return None
    elif tokens in (2, 4):
        # Both 5090 batches use the qualified input and convolution projections. The output retains stock Humming.
        if name != "NVIDIA GeForce RTX 5090" or ggml_type != 8 or shape not in ((24,2304), (32,2304), (384,2304), (1024,2304), (3072,2304)):
            return None
    elif tokens != 1:
        return None
    large_q8 = ggml_type == 8 and shape in ((1024, 2304), (2304, 3072), (3072, 2304))
    small_q8 = (is_3090 or measured_iq4) and ggml_type == 8 and shape in ((24, 2304), (384, 2304))
    if tokens == 1 and mixed_sms is None and not (large_q8 or small_q8):
        # Padded Humming output rows differ from the GGUF's 384 relative-feature rows.
        measured_types = {(384, 2304): (8, 12, 13, 14), (1024, 2304): (12, 13, 14),
                          (2304, 3072): (13, 14), (3072, 2304): (12, 13, 14, 18)}
        if name != "NVIDIA GeForce RTX 5080" or ggml_type not in measured_types.get(tuple(weight_shape), ()):
            return None
    if measured_iq4 and mixed_sms is None:
        from ..inkling.projection_streams import is_iq4_nl_donor
        if not is_iq4_nl_donor(serving.model_config):
            return None
    from vllm.utils.humming import get_heuristics_config
    baseline = get_heuristics_config(config, shape_m=tokens, **policy, device=device.index)
    if is_5080_b2 and (baseline.get('num_sms') != sms or not baseline.get('use_pdl')
                        or baseline.get('output_chunk_rows') != 0 or baseline.get('raster_group_m') != 1):
        return None
    if measured_iq4:
        # Humming aligns output rows to 256, including the narrow relative-bias and sink matrices.
        measured_sms = {(24, 2304): 4, (32, 2304): 4, (384, 2304): 8, (1024, 2304): 16, (2304, 3072): 36, (3072, 2304): 48}
        expected_sms = mixed_sms if mixed_sms is not None else measured_sms[shape]
        if baseline['num_sms'] != expected_sms:
            return None
    original_warp_n = 64 if is_3090 else 32
    if (tuple(baseline["block_shape"]) != (16, 64, 32) or tuple(baseline["warp_shape"]) != (16, original_warp_n, 32)
            or baseline["use_stream_k"] or baseline["use_f16_accum"] or baseline["num_stages"] != 3
            or baseline["num_ctas_per_sm"] != 1 or baseline["mma_type"] != "mma"):
        return None
    return json.dumps(dict(baseline, block_shape=[16, 64, 64], warp_shape=[16, 32, 64]))


def _portable_k64_decode_tuning(config, policy, shape, ggml_type, dtype, device):
    """Select the K64 tile when the existing Humming schedule preserves the reduction."""
    if (os.getenv("KAILLM_HUMMING_PORTABLE_K64") != "1" or dtype != torch.bfloat16
            or device.type != "cuda" or not policy["use_batch_invariant"] or policy["use_f16_accum"]
            or ggml_type not in _K64_PROJECTIONS.get(tuple(shape), ())
            or torch.cuda.get_device_capability(device) != (12, 0)):
        return None
    from vllm.config import get_current_vllm_config_or_none
    from vllm.utils.humming import get_heuristics_config

    serving = get_current_vllm_config_or_none()
    if (serving is None or serving.speculative_config is not None
            or serving.parallel_config.world_size_across_dp != 1 or serving.scheduler_config.max_num_seqs != 1):
        return None
    baseline = get_heuristics_config(config, shape_m=1, **policy, device=device.index)
    if not all(isinstance(baseline.get(key), (list, tuple)) for key in ("block_shape", "warp_shape")):
        return None
    expected = {
        "block_shape": [16, 64, 32], "warp_shape": [16, 32, 32], "use_stream_k": False,
        "use_f16_accum": False, "num_sms": config.shape_n // 64, "num_stages": 3,
        "num_ctas_per_sm": 1, "output_chunk_rows": 0, "use_pdl": True,
        "mma_type": "mma", "raster_group_m": 1,
    }
    normalized = dict(baseline, block_shape=list(baseline["block_shape"]), warp_shape=list(baseline["warp_shape"]))
    if normalized == expected:
        return json.dumps(dict(baseline, block_shape=[16, 64, 64], warp_shape=[16, 32, 64]))
    return None


def repack_gguf_for_humming(
    data: torch.Tensor,
    quant_type: int,
    *,
    chunk_rows: int = 128,
    prefix: str = "",
):
    """Repack raw GGUF uint8 tensor into (PackedGGUF, eff_quant_type, a_quant) for exact or --trust-me-bro mode."""
    from ..inkling.blackwell import trust_me_bro_level

    tmb_level = trust_me_bro_level()
    aq_dense = os.environ.get("KAILLM_ACT_QUANT_DENSE", "").strip().lower()
    aq_lmhead = os.environ.get("KAILLM_ACT_QUANT_LMHEAD", "").strip().lower()
    if aq_dense:
        dense_mode = aq_dense
    else:
        dense_mode = (
            os.environ.get("KAILLM_T2_DENSE_MODE", "sym4_i8")
            if (tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_DENSE", "1") != "0")
            else "off"
        )
    if aq_lmhead:
        lmhead_mode = aq_lmhead
    else:
        default_lmhead = "sym4_i8" if tmb_level >= 2 else "sym5_i8"
        lmhead_mode = (
            os.environ.get("KAILLM_T2_LMHEAD_MODE", default_lmhead)
            if (tmb_level >= 1 and os.environ.get("KAILLM_T2_Q4_LMHEAD", "1") != "0")
            else "off"
        )
    qt_i = int(quant_type)
    is_lm_head = "lm_head" in prefix
    mode = lmhead_mode if is_lm_head else dense_mode
    a_quant: str | None = None

    # Weight-precision-preserving symmetric bit widths for GGUF dense activation quantization:
    # preserves exact bit precision of Q4/IQ4 (4b), Q5 (5b), Q6 (6b), Q8 (8b) without down-quantizing!
    _PRES_BITS = {
        2: 4, 3: 4, 12: 4, 20: 4, 23: 4,  # Q4_0, Q4_1, Q4_K, IQ4_NL, IQ4_XS -> uint4
        6: 5, 7: 5, 13: 5,                 # Q5_0, Q5_1, Q5_K -> uint5
        14: 6,                             # Q6_K -> uint6
        8: 8, 9: 8,                        # Q8_0, Q8_1 -> uint8
        10: 4, 11: 4, 16: 4, 17: 4, 18: 4, 21: 4, 22: 4,  # lower-bit -> uint4 sym
    }
    if mode in ("pres_i8_tok", "pres_i8_grp", "pres_fp8_tok", "pres_fp8_grp") and qt_i in _PRES_BITS:
        tb = _PRES_BITS[qt_i]
        # Humming FP8 activations require integer weight <= 5 bits (mantissa+2); fall back to INT8 for 6/8-bit weights!
        is_fp8_req = mode.startswith("pres_fp8") and tb <= 5
        is_grp = mode.endswith("_grp")
        hbs = int(os.environ.get("KAILLM_ACT_QUANT_DENSE_HADAMARD", "0") or "0")
        if qt_i == 8 and tb == 8 and hbs <= 1:
            packed = repack_gguf(data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows)
            eff_quant_type = qt_i
        else:
            packed = repack_gguf_to_sym(
                data.detach().cpu().numpy(), qt_i, target_bits=tb, chunk_rows=chunk_rows,
                group_size=32, hadamard_block_size=hbs,
            )
            eff_quant_type = {4: 2, 5: 6, 6: 14, 8: 8}[tb]
        if is_fp8_req:
            a_quant = "humming_fp8_grp" if is_grp else "humming_fp8_tok"
        else:
            a_quant = "humming_int8_grp" if is_grp else "humming_int8_tok"
    elif mode == "sym4_i8" and qt_i in (2, 6, 8, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23):
        packed = repack_gguf_to_sym(data.detach().cpu().numpy(), qt_i, target_bits=4, chunk_rows=chunk_rows, group_size=32)
        eff_quant_type = 2  # Q4_0 layout (uint4, group_size=32, symmetric)
        a_quant = "int8"
    elif mode == "sym5_i8" and qt_i in (6, 8, 13, 14, 16, 17, 18, 20, 22, 23):
        packed = repack_gguf_to_sym(data.detach().cpu().numpy(), qt_i, target_bits=5, chunk_rows=chunk_rows, group_size=32)
        eff_quant_type = 6  # Q5_0 layout (uint5, group_size=32, symmetric)
        a_quant = "int8"
    elif mode == "sym8_i8" and qt_i == 8:
        packed = repack_gguf(data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows)
        eff_quant_type = qt_i
        a_quant = "int8"
    elif mode == "q4" and qt_i in (6, 8, 13, 14):
        packed = repack_gguf_to_q4(data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows, group_size=32)
        eff_quant_type = 12  # Q4_K layout (uint4, group_size=32, affine)
    elif mode == "q5" and qt_i in (8, 14):
        packed = repack_gguf_to_sym(data.detach().cpu().numpy(), qt_i, target_bits=5, chunk_rows=chunk_rows, group_size=32)
        eff_quant_type = 6  # Q5_0 layout (uint5, group_size=32, symmetric)
    elif mode == "mixed54":
        if any(tag in prefix for tag in ("gate_proj", "v_proj")) and qt_i in (8, 13, 14):
            packed = repack_gguf_to_q4(data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows, group_size=32)
            eff_quant_type = 12
        elif qt_i in (8, 14):
            packed = repack_gguf_to_sym(data.detach().cpu().numpy(), qt_i, target_bits=5, chunk_rows=chunk_rows, group_size=32)
            eff_quant_type = 6
        else:
            packed = repack_gguf(data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows)
            eff_quant_type = qt_i
    else:
        packed = repack_gguf(
            data.detach().cpu().numpy(), qt_i, chunk_rows=chunk_rows
        )
        eff_quant_type = qt_i
    return packed, eff_quant_type, a_quant


def _build_humming_layer_from_packed(
    packed,
    eff_quant_type: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    prefix: str = "",
    a_quant: str | None = None,
) -> GGUFHummingLinear:
    from vllm import envs
    from vllm.utils.humming import (
        HummingInputSchema,
        HummingWeightSchema,
        InputQuantizationMode,
        prepare_and_transform_humming_tensors,
    )

    # Check on CPU once. A nonzero scale that rounds to zero would silently
    # remove a group's weights, especially IQ1 or very small MXFP4 scales.
    scale = _cast_metadata(packed.scales, dtype, "weight_scale")
    zero_point = (
        _cast_metadata(packed.zero_points, dtype, "zero_point")
        if packed.zero_points is not None
        else None
    )
    tensors = {
        "weight": torch.from_numpy(packed.weight).to(device=device),
        "weight_scale": scale.to(device=device),
    }
    if zero_point is not None:
        tensors["zero_point"] = zero_point.to(device=device)

    # Humming can remove layout padding only in eight-element output vectors.
    # Align the logical row count first so arbitrary GGUF row slices also work.
    shape_n = (packed.shape[0] + 7) // 8 * 8
    if shape_n != packed.shape[0]:
        tensors = {
            name: torch.nn.functional.pad(tensor, (0, 0, 0, shape_n - packed.shape[0]))
            for name, tensor in tensors.items()
        }

    cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    use_i8 = (
        a_quant == "int8"
        and packed.zero_points is None
        and packed.bits in (4, 5, 8)
        and device.type == "cuda"
        and cap >= (8, 0)
    )
    use_hm_aq = (
        a_quant in ("humming_int8_tok", "humming_int8_grp", "humming_fp8_tok", "humming_fp8_grp")
        and packed.zero_points is None
        and packed.bits in (4, 5, 6, 8)
        and device.type == "cuda"
        and cap >= (7, 5)
    )
    if use_hm_aq and a_quant.startswith("humming_fp8") and (cap < (8, 9) or packed.bits > 5):
        # Gracefully fall back to INT8 on Ampere (sm_80/86) or >5-bit weights
        a_quant = "humming_int8_grp" if a_quant.endswith("_grp") else "humming_int8_tok"
    eff_a_quant = "int8" if use_i8 else (a_quant if use_hm_aq else None)
    hbs = int(os.environ.get("KAILLM_ACT_QUANT_DENSE_HADAMARD", "0") or "0") if use_hm_aq else 0
    if hbs > 0 and (packed.shape[1] % hbs != 0 or (hbs & (hbs - 1)) != 0):
        hbs = 0

    weight_schema = HummingWeightSchema(
        b_dtype=f"uint{packed.bits}",
        weight_scale_group_size=packed.group_size,
        has_zero_point=packed.zero_points is not None,
        is_fp_zero_point=packed.zero_points is not None,
        hadamard_block_size=hbs,
    )
    if use_i8:
        input_schema = HummingInputSchema(
            a_dtype="int8",
            input_quant_mode=InputQuantizationMode.DynamicToken,
        )
    elif use_hm_aq:
        a_dt = "float8e4m3" if eff_a_quant.startswith("humming_fp8") else "int8"
        if eff_a_quant.endswith("_grp"):
            input_schema = HummingInputSchema(
                a_dtype=a_dt,
                input_quant_mode=InputQuantizationMode.DynamicGroup,
                input_scale_group_size=packed.group_size,
            )
        else:
            input_schema = HummingInputSchema(
                a_dtype=a_dt,
                input_quant_mode=InputQuantizationMode.DynamicToken,
            )
    else:
        # Explicitly disable activation quantization, including Humming defaults.
        input_schema = HummingInputSchema(input_quant_mode=InputQuantizationMode.Disabled)
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors,
        shape_n=shape_n,
        shape_k=packed.shape[1],
        weight_schema=weight_schema,
        input_schema=input_schema,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        has_bias=False,
        torch_dtype=dtype,
        device=device,
    )
    policy = {
        "gemm_type": "dense",
        "use_f16_accum": False,
        # Keep each K reduction in one warp when batch-invariant GEMMs are requested.
        "use_batch_invariant": envs.VLLM_BATCH_INVARIANT
        or os.environ.get("KAILLM_HUMMING_DETERMINISTIC", "0") == "1",
    }
    # Track B Round 3: Optional hybrid M >= fp8_min_m native FP8/INT8 W8A8 (torch._scaled_mm / torch._int_mm)
    # Zero regression on M < fp8_min_m (runs untouched Humming WNA16), 1.34x-1.91x faster on prefill & batched MTP
    # across Ampere (sm_80+ INT8), Hopper (sm_90 FP8/INT8), and Blackwell (sm_120 FP8/INT8).
    fp8_w_col = None
    fp8_w_scale = None
    fp8_min_m = 0
    fp8_dense_env = os.environ.get("KAILLM_ACT_QUANT_DENSE_FP8", "").strip().lower()
    if fp8_dense_env and fp8_dense_env not in ("0", "off", "false", "none") and device.type == "cuda" and cap >= (8, 0):
        is_lm_head = ("lm_head" in prefix) or (packed.shape[0] >= 65536)
        is_post_attn = any(tok in prefix for tok in ("o_proj", "out_proj", "down_proj"))
        force_i8 = fp8_dense_env.startswith("int8_") or (cap < (8, 9))
        base_env = fp8_dense_env.removeprefix("int8_")
        want_w8a8 = (
            (base_env == "all")
            or (base_env == "nolmhead" and not is_lm_head)
            or (base_env == "prenorm" and (not is_lm_head) and (not is_post_attn))
            or (base_env == "q8" and (packed.bits == 8 or is_lm_head))
            or (base_env == "lmhead" and is_lm_head)
        )
        n_rows, k_cols = packed.shape
        if want_w8a8 and (k_cols % 16 == 0) and (n_rows >= 16):
            n_pad16 = (n_rows + 15) // 16 * 16
            w_f32 = _reconstruct_packed_f32(packed)
            if n_pad16 != n_rows:
                w_f32 = np.pad(w_f32, ((0, n_pad16 - n_rows), (0, 0)), mode="constant")
            w_t = torch.from_numpy(w_f32).to(device=device, dtype=torch.float32)
            if force_i8:
                w_sc = (w_t.abs().amax(dim=1, keepdim=True) * (1.0 / 127.0)).clamp_min(1.0e-8)
                fp8_w_col = torch.round(w_t / w_sc).clamp(-127.0, 127.0).to(torch.int8).t()
            else:
                w_sc = (w_t.abs().amax(dim=1, keepdim=True) * (1.0 / 448.0)).clamp_min(1.0e-8)
                fp8_w_col = (w_t / w_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t()
            fp8_w_scale = w_sc.t().contiguous()
            del w_t, w_sc, w_f32
            if is_lm_head:
                fp8_min_m = int(os.environ.get("KAILLM_ACT_QUANT_LMHEAD_FP8_MIN_M", "32" if force_i8 else "1") or "1")
                if force_i8:
                    fp8_min_m = max(17, fp8_min_m)
            else:
                default_min_m = "256" if cap >= (10, 0) else "2048"
                fp8_min_m = int(os.environ.get("KAILLM_ACT_QUANT_DENSE_FP8_MIN_M", default_min_m) or default_min_m)
                if force_i8:
                    fp8_min_m = max(17, fp8_min_m)

    if use_i8 or use_hm_aq:
        return GGUFHummingLinear(
            config, tensors, shape=packed.shape, dtype=dtype, compute_config=json.dumps(policy),
            a_quant=eff_a_quant, hadamard_block_size=hbs,
            fp8_weight_col=fp8_w_col, fp8_weight_scale=fp8_w_scale, fp8_min_m=fp8_min_m,
        )
    layer = GGUFHummingLinear(
        config, tensors, shape=packed.shape, dtype=dtype, compute_config=json.dumps(policy),
        decode_tuning=_inkling_q8_decode_tuning(config, policy, packed.shape, eff_quant_type, dtype, device),
        two_row_tuning=_inkling_q8_decode_tuning(config, policy, packed.shape, eff_quant_type, dtype, device, 2),
        four_row_tuning=_inkling_q8_decode_tuning(config, policy, packed.shape, eff_quant_type, dtype, device, 4),
        fp8_weight_col=fp8_w_col, fp8_weight_scale=fp8_w_scale, fp8_min_m=fp8_min_m,
    )
    if prefix and device.type == "cuda" and dtype == torch.bfloat16 and layer.decode_tuning is None:
        from ..inkling.dondon_5090 import attention_decode_tuning
        layer.dondon_m_decode_tuning = attention_decode_tuning(layer, eff_quant_type, prefix, device)
    if layer.decode_tuning is None and layer.dondon_m_decode_tuning is None:
        layer.decode_tuning = _portable_k64_decode_tuning(config, policy, packed.shape, eff_quant_type, dtype, device)
    return layer


def prepare_fused_gguf_humming(
    packed_list: list,
    eff_quant_type: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    a_quant: str | None = None,
) -> GGUFHummingLinear:
    """Concatenate compatible PackedGGUF projections along output rows into one Humming GEMM."""
    from .gguf_repack import PackedGGUF

    p0 = packed_list[0]
    weight = np.concatenate([p.weight for p in packed_list], axis=0)
    scales = np.concatenate([p.scales for p in packed_list], axis=0)
    zps = (
        np.concatenate([p.zero_points for p in packed_list], axis=0)
        if p0.zero_points is not None
        else None
    )
    total_n = sum(p.shape[0] for p in packed_list)
    fused = PackedGGUF(
        weight=weight,
        scales=scales,
        zero_points=zps,
        bits=p0.bits,
        group_size=p0.group_size,
        shape=(total_n, p0.shape[1]),
    )
    return _build_humming_layer_from_packed(fused, eff_quant_type, dtype, device, prefix="", a_quant=a_quant)


def prepare_gguf_humming(
    data: torch.Tensor,
    quant_type: int,
    dtype: torch.dtype,
    *,
    chunk_rows: int = 128,
    prefix: str = "",
) -> GGUFHummingLinear:
    """Decode metadata once, repack integer bits, and prepare Humming GEMM."""
    if int(quant_type) not in SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported GGUF Humming type: {quant_type}")
    if data.dtype != torch.uint8 or data.ndim != 2:
        raise ValueError("Humming GGUF input must be a two-dimensional uint8 tensor")
    if not data.is_cuda or torch.version.hip is not None:
        raise ValueError("GGUF Humming acceleration requires an NVIDIA CUDA device")
    if torch.cuda.get_device_capability(data.device) < (7, 5):
        raise ValueError("GGUF Humming acceleration requires NVIDIA SM75 or newer")
    from ..inkling import blackwell
    if not blackwell.has_tensor_cores(data.device):
        raise ValueError("GGUF Humming acceleration requires NVIDIA Tensor Cores")
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("GGUF Humming requires FP16 or BF16 activations")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability(data.device) < (8, 0):
        raise ValueError("BF16 Humming activation requires NVIDIA SM80 or newer")
    if not humming_available():
        raise ImportError(f"GGUF Humming requires humming-kernels>={MIN_HUMMING_VERSION}")
    packed, eff_quant_type, a_quant = repack_gguf_for_humming(data, quant_type, chunk_rows=chunk_rows, prefix=prefix)
    return _build_humming_layer_from_packed(packed, eff_quant_type, dtype, data.device, prefix=prefix, a_quant=a_quant)
