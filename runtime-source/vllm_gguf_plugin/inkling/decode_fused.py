# SPDX-License-Identifier: Apache-2.0
"""Super-fused Blackwell sm_120 CUDA decode kernels (conv + post_projection + write_kv, conv+add, attn_rms, mix)."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_decode_fused.cu"
BUILD_CONTRACT = "sm86-inkling-decode-fused-v4"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_decode_fused", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_decode_fused requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, ll, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong, ctypes.c_float
        for fn_name in ("inkling_decode_pre_attn_fused", "inkling_decode_pre_attn_fused_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i, p, i, p, i, p, i, p, i, p, i,
                p, p, p, p, p,
                p, i, ll, ll, ll,
                p, i, i,
                p, ll, ll, ll,
                p,
                p, p,
                f, f, f,
                i, i, i, p,
            ]
            fn.restype = i
        lib.inkling_conv_add_2304.argtypes = [
            p, i, i, p,
            p, i, ll, ll, ll,
            p, i, i,
            p, i,
            p, i, i, p,
        ]
        lib.inkling_conv_add_2304.restype = i
        for fn_name in ("inkling_attn_rms_2304", "inkling_attn_rms_2304_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                i, p, p, p, i, i, i, p, p, p, p, p, p, f, i, p,
            ]
            fn.restype = i
        lib.inkling_mix_2pass.argtypes = [p, p, i, p, i, p, p, p, i, p]
        lib.inkling_mix_2pass.restype = i
        for fn_name in ("inkling_verify_pre_attn_fused", "inkling_verify_pre_attn_fused_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, i, p, i, p, i, p, i, p, i, p, i,
                p, p, p, p, p,
                p, i, ll, ll, ll, i,
                p, i, i,
                p, p, p, p,
                p, ll, ll, ll,
                p,
                p, p,
                f, f, f,
                i, i, i, i, p,
            ]
            fn.restype = i
        lib.inkling_verify_conv_add_2304.argtypes = [
            p, i, i, p,
            p, i, ll, ll, ll, i,
            p, i, i,
            p, p, p, p,
            p, i,
            p, i, i, i, p,
        ]
        lib.inkling_verify_conv_add_2304.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _check(code: int, what: str):
    if code:
        raise RuntimeError(f"inkling_decode_fused {what} failed with CUDA error {code}")


def _mix_scratch(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SCRATCH.get(idx)
    if s is None:
        s = (
            torch.empty(64 * 8, dtype=torch.float32, device=device),
            torch.empty(64 * 4 * 8, dtype=torch.float32, device=device),
        )
        _SCRATCH[idx] = s
    return s


def _dt_code(dt: torch.dtype) -> int:
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    return 0


def can_fuse_conv_decode(conv_state, T: int):
    """Return (states, sidx) if conv_state is in pure decode-only CUDA-graph-safe mode for T tokens."""
    from .conv import BATCHED, TRITON_DECODE
    from .conv_graph import ConvGraphMetadata
    if not (BATCHED and TRITON_DECODE) or T < 1:
        return None
    md = conv_state.metadata()
    if md is None or isinstance(md, ConvGraphMetadata):
        return None
    st = conv_state.states()
    if not st.is_cuda or st.shape[-1] != 3 or conv_state.n_conv != 4:
        return None
    if st.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    nd = int(md.num_decodes)
    if int(md.num_prefills) or nd != T or int(md.num_decode_tokens) != nd:
        return None
    sidx = md.state_indices_tensor_d.reshape(nd, -1)[:, 0]
    if sidx.dtype not in (torch.int32, torch.int64):
        return None
    return st, sidx


def can_fuse_conv_verify(conv_state, T: int):
    """Return (states, slots, offsets, seq_lens, accepted, verify) for ConvGraphMetadata spec verify."""
    from .conv import BATCHED, TRITON_DECODE
    from .conv_graph import ConvGraphMetadata
    if not (BATCHED and TRITON_DECODE) or T < 1 or T > 64:
        return None
    md = conv_state.metadata()
    if md is None or not isinstance(md, ConvGraphMetadata):
        return None
    if md.verify is None or md.accepted is None:
        return None
    st = conv_state.states()
    if not st.is_cuda or st.shape[-1] < 3 or conv_state.n_conv != 4:
        return None
    if st.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    n = int(md.verify.shape[0])
    if (n < 1 or md.offsets.shape[0] < n + 1 or md.block_table.shape[0] < n
            or md.seq_lens.shape[0] < n or md.accepted.shape[0] < n):
        return None
    slots = md.slots()[:n]
    if slots.dtype not in (torch.int32, torch.int64):
        return None
    if md.offsets.dtype != torch.int32 or md.seq_lens.dtype != torch.int32 or md.accepted.dtype != torch.int32:
        return None
    return st, slots, md.offsets[:n + 1], md.seq_lens[:n], md.accepted[:n], md.verify[:n]


def decode_pre_attn_fused(
    q_in: torch.Tensor,
    kp_in: torch.Tensor,
    vp_in: torch.Tensor,
    rel_in: torch.Tensor,
    dk_in: torch.Tensor | None,
    dv_in: torch.Tensor | None,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    q_clip: torch.Tensor,
    rel_clip: torch.Tensor,
    tau: torch.Tensor | None,
    st: torch.Tensor,
    sidx: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    qk_clip: float,
    rel_clip_thr: float,
    eps: float,
    is_full: bool,
):
    """1-launch k_conv + v_conv + post_projection(q,k,v,rel) + write_kv -> (q_out [T,24,128], rel_out [T,24,16])."""
    T = q_in.shape[0]
    dev = q_in.device
    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qi = q_in if (q_in.dtype == target_dt and q_in.stride(-1) == 1) else q_in.to(target_dt).contiguous()
    kpi = kp_in if (kp_in.dtype == target_dt and kp_in.stride(-1) == 1) else kp_in.to(target_dt).contiguous()
    vpi = vp_in if (vp_in.dtype == target_dt and vp_in.stride(-1) == 1) else vp_in.to(target_dt).contiguous()
    ri = rel_in if (rel_in.dtype == target_dt and rel_in.stride(-1) == 1) else rel_in.to(target_dt).contiguous()
    has_dyn = dk_in is not None and dv_in is not None
    dki = (dk_in if (dk_in.dtype == target_dt and dk_in.stride(-1) == 1) else dk_in.to(target_dt).contiguous()) if has_dyn else None
    dvi = (dv_in if (dv_in.dtype == target_dt and dv_in.stride(-1) == 1) else dv_in.to(target_dt).contiguous()) if has_dyn else None
    kc = k_conv if (k_conv.dtype == torch.float32 and k_conv.is_contiguous()) else k_conv.float().contiguous()
    vc = v_conv if (v_conv.dtype == torch.float32 and v_conv.is_contiguous()) else v_conv.float().contiguous()
    qc = q_clip if (q_clip.dtype == torch.float32 and q_clip.is_contiguous()) else q_clip.float().contiguous()
    rc = rel_clip if (rel_clip.dtype == torch.float32 and rel_clip.is_contiguous()) else rel_clip.float().contiguous()
    tau_c = (tau if (tau.dtype == torch.float32 and tau.is_contiguous()) else tau.float().contiguous()) if is_full else None

    q_out = torch.empty((T, 24, 128), dtype=torch.float32, device=dev)
    rel_out = torch.empty((T, 24, 16), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_decode_pre_attn_fused_f16 if is_f16 else lib.inkling_decode_pre_attn_fused
    _check(fn(
        qi.data_ptr(), qi.stride(0),
        kpi.data_ptr(), kpi.stride(0),
        vpi.data_ptr(), vpi.stride(0),
        ri.data_ptr(), ri.stride(0),
        dki.data_ptr() if has_dyn else None, dki.stride(0) if has_dyn else 0,
        dvi.data_ptr() if has_dyn else None, dvi.stride(0) if has_dyn else 0,
        kc.data_ptr(), vc.data_ptr(), qc.data_ptr(), rc.data_ptr(),
        tau_c.data_ptr() if is_full else None,
        st.data_ptr(), 1 if st.dtype == target_dt else 0,
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)),
        sidx.data_ptr(), int(sidx.stride(0)), 1 if sidx.dtype == torch.int64 else 0,
        cache.data_ptr(), int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        slot_mapping.data_ptr(),
        q_out.data_ptr(), rel_out.data_ptr(),
        float(qk_clip), float(rel_clip_thr), float(eps),
        1 if has_dyn else 0, 1 if is_full else 0, T, stream,
    ), "decode_pre_attn_fused")
    return q_out, rel_out


def conv_add_2304(
    x: torch.Tensor,
    w: torch.Tensor,
    st: torch.Tensor,
    sidx: torch.Tensor,
    offset: int,
    res: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-launch 4-tap static conv (C=2304) + optional FP32 residual add -> [T, 2304] float32."""
    T = x.shape[0]
    dev = x.device
    xin = x if (x.dtype in (torch.bfloat16, torch.float16, torch.float32) and x.stride(-1) == 1) else x.float().contiguous()
    wc = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    rc = None if res is None else (res if (res.dtype == torch.float32 and res.stride(-1) == 1) else res.float().contiguous())
    out = torch.empty((T, 2304), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_conv_add_2304(
        xin.data_ptr(), _dt_code(xin.dtype), int(xin.stride(0)),
        wc.data_ptr(),
        st.data_ptr(), _dt_code(st.dtype),
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)),
        sidx.data_ptr(), int(sidx.stride(0)), 1 if sidx.dtype == torch.int64 else 0,
        rc.data_ptr() if rc is not None else None, int(rc.stride(0)) if rc is not None else 0,
        out.data_ptr(), int(offset), T, stream,
    ), "conv_add_2304")
    return out


def attn_rms_1(x: torch.Tensor, w: torch.Tensor, eps: float, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    T = x.shape[0]
    dev = x.device
    x0 = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    w0 = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    is_f16 = out_dtype == torch.float16
    o0 = torch.empty((T, 2304), dtype=torch.float16 if is_f16 else torch.bfloat16, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_attn_rms_2304_f16 if is_f16 else lib.inkling_attn_rms_2304
    _check(fn(
        1, x0.data_ptr(), None, None, int(x0.stride(0)), 0, 0,
        w0.data_ptr(), None, None, o0.data_ptr(), None, None, float(eps), T, stream,
    ), "attn_rms_1")
    return o0


def attn_rms_3(xs: list[torch.Tensor], ws: tuple[torch.Tensor, torch.Tensor, torch.Tensor], eps: float,
               out_dtype: torch.dtype = torch.bfloat16) -> list[torch.Tensor]:
    T = xs[0].shape[0]
    dev = xs[0].device
    x0 = xs[0] if (xs[0].dtype == torch.float32 and xs[0].stride(-1) == 1) else xs[0].float().contiguous()
    x1 = xs[1] if (xs[1].dtype == torch.float32 and xs[1].stride(-1) == 1) else xs[1].float().contiguous()
    x2 = xs[2] if (xs[2].dtype == torch.float32 and xs[2].stride(-1) == 1) else xs[2].float().contiguous()
    w0 = ws[0] if (ws[0].dtype == torch.float32 and ws[0].is_contiguous()) else ws[0].float().contiguous()
    w1 = ws[1] if (ws[1].dtype == torch.float32 and ws[1].is_contiguous()) else ws[1].float().contiguous()
    w2 = ws[2] if (ws[2].dtype == torch.float32 and ws[2].is_contiguous()) else ws[2].float().contiguous()
    is_f16 = out_dtype == torch.float16
    odt = torch.float16 if is_f16 else torch.bfloat16
    o0 = torch.empty((T, 2304), dtype=odt, device=dev)
    o1 = torch.empty((T, 2304), dtype=odt, device=dev)
    o2 = torch.empty((T, 2304), dtype=odt, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_attn_rms_2304_f16 if is_f16 else lib.inkling_attn_rms_2304
    _check(fn(
        3, x0.data_ptr(), x1.data_ptr(), x2.data_ptr(), int(x0.stride(0)), int(x1.stride(0)), int(x2.stride(0)),
        w0.data_ptr(), w1.data_ptr(), w2.data_ptr(), o0.data_ptr(), o1.data_ptr(), o2.data_ptr(),
        float(eps), T, stream,
    ), "attn_rms_3")
    return [o0, o1, o2]


def mix_2pass(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    states = [b if (b.dtype == torch.float32 and b.stride(-1) == 1) else b.float().contiguous() for b in blocks]
    c = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1) else cur.float().contiguous()
    states.append(c)
    S = len(states)
    T = c.shape[0]
    q = query if (query.dtype == torch.float32 and query.is_contiguous()) else query.float().contiguous()
    nq = q.shape[0]
    dev = c.device
    inv_rms, scores = _mix_scratch(dev)
    out = torch.empty((T, nq, 2304), dtype=torch.float32, device=dev)
    ptrs = (ctypes.c_void_p * S)(*(s.data_ptr() for s in states))
    strides = (ctypes.c_int * S)(*(int(s.stride(0)) for s in states))
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_mix_2pass(
        ptrs, strides, S, q.data_ptr(), nq, inv_rms.data_ptr(), scores.data_ptr(), out.data_ptr(), T, stream,
    ), "mix_2pass")
    return out


def verify_pre_attn_fused(
    q_in: torch.Tensor,
    kp_in: torch.Tensor,
    vp_in: torch.Tensor,
    rel_in: torch.Tensor,
    dk_in: torch.Tensor | None,
    dv_in: torch.Tensor | None,
    k_conv: torch.Tensor,
    v_conv: torch.Tensor,
    q_clip: torch.Tensor,
    rel_clip: torch.Tensor,
    tau: torch.Tensor | None,
    st: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted: torch.Tensor,
    verify: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    qk_clip: float,
    rel_clip_thr: float,
    eps: float,
    is_full: bool,
):
    """1-launch ConvGraphMetadata verify/prefill k_conv+v_conv+post_proj+write_kv -> (q_out, rel_out)."""
    T = q_in.shape[0]
    num_reqs = slots.shape[0]
    dev = q_in.device
    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qi = q_in if (q_in.dtype == target_dt and q_in.stride(-1) == 1) else q_in.to(target_dt).contiguous()
    kpi = kp_in if (kp_in.dtype == target_dt and kp_in.stride(-1) == 1) else kp_in.to(target_dt).contiguous()
    vpi = vp_in if (vp_in.dtype == target_dt and vp_in.stride(-1) == 1) else vp_in.to(target_dt).contiguous()
    ri = rel_in if (rel_in.dtype == target_dt and rel_in.stride(-1) == 1) else rel_in.to(target_dt).contiguous()
    has_dyn = dk_in is not None and dv_in is not None
    dki = (dk_in if (dk_in.dtype == target_dt and dk_in.stride(-1) == 1) else dk_in.to(target_dt).contiguous()) if has_dyn else None
    dvi = (dv_in if (dv_in.dtype == target_dt and dv_in.stride(-1) == 1) else dv_in.to(target_dt).contiguous()) if has_dyn else None
    kc = k_conv if (k_conv.dtype == torch.float32 and k_conv.is_contiguous()) else k_conv.float().contiguous()
    vc = v_conv if (v_conv.dtype == torch.float32 and v_conv.is_contiguous()) else v_conv.float().contiguous()
    qc = q_clip if (q_clip.dtype == torch.float32 and q_clip.is_contiguous()) else q_clip.float().contiguous()
    rc = rel_clip if (rel_clip.dtype == torch.float32 and rel_clip.is_contiguous()) else rel_clip.float().contiguous()
    tau_c = (tau if (tau.dtype == torch.float32 and tau.is_contiguous()) else tau.float().contiguous()) if is_full else None
    off_c = offsets if offsets.is_contiguous() else offsets.contiguous()
    seq_c = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
    acc_c = accepted if accepted.is_contiguous() else accepted.contiguous()
    ver_c = verify if verify.is_contiguous() else verify.contiguous()

    q_out = torch.empty((T, 24, 128), dtype=torch.float32, device=dev)
    rel_out = torch.empty((T, 24, 16), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_verify_pre_attn_fused_f16 if is_f16 else lib.inkling_verify_pre_attn_fused
    _check(fn(
        qi.data_ptr(), qi.stride(0),
        kpi.data_ptr(), kpi.stride(0),
        vpi.data_ptr(), vpi.stride(0),
        ri.data_ptr(), ri.stride(0),
        dki.data_ptr() if has_dyn else None, dki.stride(0) if has_dyn else 0,
        dvi.data_ptr() if has_dyn else None, dvi.stride(0) if has_dyn else 0,
        kc.data_ptr(), vc.data_ptr(), qc.data_ptr(), rc.data_ptr(),
        tau_c.data_ptr() if is_full else None,
        st.data_ptr(), 1 if st.dtype == target_dt else 0,
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)), int(st.shape[-1]),
        slots.data_ptr(), int(slots.stride(0)), 1 if slots.dtype == torch.int64 else 0,
        off_c.data_ptr(), seq_c.data_ptr(), acc_c.data_ptr(), ver_c.data_ptr(),
        cache.data_ptr(), int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        slot_mapping.data_ptr(),
        q_out.data_ptr(), rel_out.data_ptr(),
        float(qk_clip), float(rel_clip_thr), float(eps),
        1 if has_dyn else 0, 1 if is_full else 0, T, num_reqs, stream,
    ), "verify_pre_attn_fused")
    return q_out, rel_out


def verify_conv_add_2304(
    x: torch.Tensor,
    w: torch.Tensor,
    st: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted: torch.Tensor,
    verify: torch.Tensor,
    offset: int,
    res: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-launch ConvGraphMetadata verify/prefill 4-tap conv (C=2304) + optional FP32 residual add."""
    T = x.shape[0]
    num_reqs = slots.shape[0]
    dev = x.device
    xin = x if (x.dtype in (torch.bfloat16, torch.float16, torch.float32) and x.stride(-1) == 1) else x.float().contiguous()
    wc = w if (w.dtype == torch.float32 and w.is_contiguous()) else w.float().contiguous()
    rc = None if res is None else (res if (res.dtype == torch.float32 and res.stride(-1) == 1) else res.float().contiguous())
    off_c = offsets if offsets.is_contiguous() else offsets.contiguous()
    seq_c = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
    acc_c = accepted if accepted.is_contiguous() else accepted.contiguous()
    ver_c = verify if verify.is_contiguous() else verify.contiguous()
    out = torch.empty((T, 2304), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_verify_conv_add_2304(
        xin.data_ptr(), _dt_code(xin.dtype), int(xin.stride(0)),
        wc.data_ptr(),
        st.data_ptr(), _dt_code(st.dtype),
        int(st.stride(0)), int(st.stride(1)), int(st.stride(2)), int(st.shape[-1]),
        slots.data_ptr(), int(slots.stride(0)), 1 if slots.dtype == torch.int64 else 0,
        off_c.data_ptr(), seq_c.data_ptr(), acc_c.data_ptr(), ver_c.data_ptr(),
        rc.data_ptr() if rc is not None else None, int(rc.stride(0)) if rc is not None else 0,
        out.data_ptr(), int(offset), T, num_reqs, stream,
    ), "verify_conv_add_2304")
    return out
