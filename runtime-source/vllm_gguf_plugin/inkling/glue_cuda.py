# SPDX-License-Identifier: Apache-2.0
"""Fast Blackwell sm_120 CUDA kernels for Inkling glue ops and skinny BF16 projections."""

from __future__ import annotations

import ctypes
from ..native.platform_compat import load_shared_library
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from ..native.cuda_architecture import bind_library_architecture, device_architecture
from ..quantization.yaqa_cuda import build_cuda_library

SOURCE = Path(__file__).parents[1] / "native/kernels/inkling_glue_cuda.cu"
BUILD_CONTRACT = "sm86-inkling-glue-cuda-v10"

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}


@lru_cache(maxsize=4)
def _build(architecture=None):
    return build_cuda_library(SOURCE, BUILD_CONTRACT, "inkling_glue_cuda", architecture=architecture)


def library(device: torch.device) -> ctypes.CDLL:
    dev = torch.device(device)
    architecture = device_architecture(torch.cuda.get_device_capability(dev))
    if architecture is None:
        raise RuntimeError("inkling_glue_cuda requires a supported CUDA architecture")
    identity = _build(architecture)
    key = json.dumps(identity, sort_keys=True)
    bind_library_architecture(key, architecture)
    if key not in _LIBRARIES:
        lib = load_shared_library(identity["library"])
        p, i, f, ll = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_longlong
        for fn_name in ("inkling_skinny_bf16_gemv", "inkling_skinny_f16_gemv"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, p, i, i, i, i, p]
            fn.restype = i
        lib.inkling_ctrl_fused.argtypes = [
            i, i,
            p, p, p, p,
            p, p, p, p, p, p, p, p, p,
            p, p, p, p,
            i, i, i, i, i, i, f, p,
        ]
        lib.inkling_ctrl_fused.restype = i
        lib.inkling_mix_fused.argtypes = [p, p, i, p, i, p, i, p]
        lib.inkling_mix_fused.restype = i
        for fn_name in ("inkling_rms_pair_route", "inkling_rms_pair_route_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i, f, p, p, f, p, p, p, p, p, p, i, p]
            fn.restype = i
        for fn_name in ("inkling_rms_pair_route_pruned", "inkling_rms_pair_route_pruned_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i, f, p, p, f, p, p, p, p, p, p, i, i, f, i, p]
            fn.restype = i
        for fn_name in ("inkling_gate_attn", "inkling_gate_attn_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, i, p, p, i, p]
            fn.restype = i
        for fn_name in ("inkling_rms_pair_2304", "inkling_rms_pair_2304_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, p, i, f, p, p, i, p]
            fn.restype = i
        lib.inkling_router_logits_topk8_128.argtypes = [p, p, f, p, p, i, p]
        lib.inkling_router_logits_topk8_128.restype = i
        lib.inkling_router_logits_topk_pruned_128.argtypes = [p, p, f, p, p, i, i, f, i, p]
        lib.inkling_router_logits_topk_pruned_128.restype = i
        lib.inkling_inv_rms_rows_2304.argtypes = [p, p, ll, f, i, p]
        lib.inkling_inv_rms_rows_2304.restype = i
        lib.inkling_ctrl_up_blend_f32.argtypes = [p, p, p, p, p, p, ll, ll, i, p]
        lib.inkling_ctrl_up_blend_f32.restype = i
        for fn_name in ("inkling_markov_gru_step_256", "inkling_markov_gru_step_256_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [p, i, p, p, p, p, p, p, i, i, p]
            fn.restype = i
        lib.inkling_fill_rows_neginf.argtypes = [p, p, i, i, i, ll, ll, p]
        lib.inkling_fill_rows_neginf.restype = i
        for fn_name in ("inkling_markov_topk_gather_sample", "inkling_markov_topk_gather_sample_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, p, i, p, i, p, p, p, p, p, p, p, p, p,
                i, i, i, i, ll, ll, i, f, f, p,
            ]
            fn.restype = i
        for fn_name in ("inkling_flash_draft_local_g3", "inkling_flash_draft_local_g3_f16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = [
                p, p, p, p, i, p, p, p, p, p, p,
                i, i, i, i, i, i,
                ll, ll, ll, ll, ll, ll, ll, ll, ll, ll, ll, p,
            ]
            fn.restype = i
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _check(code: int, what: str):
    if code:
        raise RuntimeError(f"inkling_glue_cuda {what} failed with CUDA error {code}")


def _scratch(device: torch.device) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SCRATCH.get(idx)
    if s is None:
        s = {
            "g_ws": torch.empty(3 * 64 * 64, dtype=torch.float32, device=device),
            "h_f32": torch.empty((32, 2304), dtype=torch.float32, device=device),
            "probs": torch.empty((32, 128), dtype=torch.float32, device=device),
            "sel": torch.empty((32, 128), dtype=torch.float32, device=device),
        }
        _SCRATCH[idx] = s
    return s


def skinny_bf16_gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, 2304] bf16/fp16, w [N, 2304] bf16/fp16 -> [M, N] bf16/fp16 (1 <= M <= 16)."""
    M, K = x.shape
    N = w.shape[0]
    dev = x.device
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    is_f16 = x.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    xin = x if (x.dtype == target_dt and x.stride(-1) == 1) else x.to(target_dt).contiguous()
    win = w if (w.dtype == target_dt and w.is_contiguous()) else w.to(target_dt).contiguous()
    out = torch.empty((M, N), dtype=target_dt, device=dev)
    fn = lib.inkling_skinny_f16_gemv if is_f16 else lib.inkling_skinny_bf16_gemv
    _check(fn(
        xin.data_ptr(), win.data_ptr(), out.data_ptr(), M, N, K, xin.stride(0), stream
    ), "skinny_bf16_gemv")
    return out


def _ensure_ctrl_weights(layer, use_bf16: bool):
    tag = "_ctrl_bf16_ready" if use_bf16 else "_ctrl_f32_ready"
    if getattr(layer, tag, False):
        return
    for name in ("q", "k", "v", "ffn"):
        for kind in ("down", "gain", "forget"):
            attr = f"ctrl_{name}_{kind}"
            p = getattr(layer, attr)
            if use_bf16:
                t = p.detach().to(torch.bfloat16).contiguous()
                setattr(layer, f"_{attr}_bf16", t)
            else:
                t = p.detach() if (p.dtype == torch.float32 and p.is_contiguous()) else p.detach().float().contiguous()
                setattr(layer, f"_{attr}_f32", t)
    if use_bf16 and os.getenv("KAILLM_CTRL_FREE_F32", "1") != "0":
        # Free FP32 duplicate weights on GPU (~113 MiB saved across 12 looped layers)
        for name in ("q", "k", "v", "ffn"):
            for kind in ("down", "gain", "forget"):
                p = getattr(layer, f"ctrl_{name}_{kind}")
                if p.is_cuda and p.dtype == torch.float32:
                    p.data = torch.empty(0, dtype=torch.float32, device=p.device)
    setattr(layer, tag, True)


def _inv_rms_rows(x: torch.Tensor, eps: float) -> torch.Tensor:
    T = x.shape[0]
    dev = x.device
    xin = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    out = torch.empty(T, dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_inv_rms_rows_2304(xin.data_ptr(), out.data_ptr(), int(xin.stride(0)), float(eps), T, stream),
           "inv_rms_rows_2304")
    return out


def _ctrl_up_blend_f32(cur: torch.Tensor, msg: torch.Tensor, g: torch.Tensor,
                       gain: torch.Tensor, forget: torch.Tensor) -> torch.Tensor:
    T, D = cur.shape
    dev = cur.device
    c = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1) else cur.float().contiguous()
    m = msg if (msg.dtype == torch.float32 and msg.stride(-1) == 1) else msg.float().contiguous()
    gg = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.float().contiguous()
    out = torch.empty((T, D), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_ctrl_up_blend_f32(
        c.data_ptr(), m.data_ptr(), gg.data_ptr(), gain.data_ptr(), forget.data_ptr(), out.data_ptr(),
        int(c.stride(0)), int(m.stride(0)), T, stream,
    ), "ctrl_up_blend_f32")
    return out


def _ctrl_prefill_f32(cur: torch.Tensor, msg: torch.Tensor, down: torch.Tensor, gain: torch.Tensor,
                      forget: torch.Tensor, eps: float, inv_c: torch.Tensor | None = None,
                      g_c: torch.Tensor | None = None) -> torch.Tensor:
    """Fused controller for prefill (T > 32): exact FP32 (T1/L1) or BF16 Tensor Core (L2/L3)."""
    D = cur.shape[-1]
    c = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1) else cur.float().contiguous()
    m = msg if (msg.dtype == torch.float32 and msg.stride(-1) == 1) else msg.float().contiguous()
    if inv_c is None:
        inv_c = _inv_rms_rows(c, eps)
    inv_m = _inv_rms_rows(m, eps)
    if down.dtype == torch.bfloat16:
        if g_c is None:
            g_c = torch.mm(c.to(torch.bfloat16), down[:, :D].t()).float()
        g_m = torch.mm(m.to(torch.bfloat16), down[:, D:].t()).float()
        g_bf = (g_c * inv_c.unsqueeze(1) + g_m * inv_m.unsqueeze(1)).to(torch.bfloat16)
        ga = torch.mm(g_bf, gain.t()).float().tanh_()
        fo = torch.mm(g_bf, forget.t()).float().tanh_()
        return c - fo * c + ga * m
    if g_c is None:
        g_c = torch.mm(c, down[:, :D].t())
    g_m = torch.mm(m, down[:, D:].t())
    g = g_c * inv_c.unsqueeze(1) + g_m * inv_m.unsqueeze(1)
    return _ctrl_up_blend_f32(c, m, g, gain, forget)


def _ctrl_use_bf16(device=None) -> bool:
    from . import blackwell
    if device is not None and blackwell.is_turing(device):
        return False
    env = os.getenv("KAILLM_CTRL_BF16")
    if env is not None:
        return env == "1"
    return blackwell.trust_me_bro_level() >= 2


def ctrl_fused_qkv(inputs: list[torch.Tensor], messages: torch.Tensor, layer, eps: float = 1e-6) -> list[torch.Tensor]:
    """Fused q/k/v loop controllers (weight-reusing CUDA for T<=32, fast GEMM for T>32)."""
    T, D = inputs[0].shape
    dev = inputs[0].device
    use_bf16 = _ctrl_use_bf16(dev)
    _ensure_ctrl_weights(layer, use_bf16)
    suf = "_bf16" if use_bf16 else "_f32"
    if T > 32:
        if not use_bf16 and inputs[0].data_ptr() == inputs[1].data_ptr() == inputs[2].data_ptr():
            c0 = inputs[0] if (inputs[0].dtype == torch.float32 and inputs[0].stride(-1) == 1) else inputs[0].float().contiguous()
            inv_c = _inv_rms_rows(c0, eps)
            qkv_dc = getattr(layer, "_ctrl_qkv_down_c_f32", None)
            if qkv_dc is None:
                qkv_dc = torch.cat([
                    layer._ctrl_q_down_f32[:, :D],
                    layer._ctrl_k_down_f32[:, :D],
                    layer._ctrl_v_down_f32[:, :D],
                ], dim=0).contiguous()
                layer._ctrl_qkv_down_c_f32 = qkv_dc
            g_all_c = torch.mm(c0, qkv_dc.t())
            return [
                _ctrl_prefill_f32(c0, messages[:, j],
                                  getattr(layer, f"_ctrl_{nm}_down_f32"),
                                  getattr(layer, f"_ctrl_{nm}_gain_f32"),
                                  getattr(layer, f"_ctrl_{nm}_forget_f32"),
                                  eps, inv_c=inv_c, g_c=g_all_c[:, j * 64:(j + 1) * 64])
                for j, nm in enumerate(("q", "k", "v"))
            ]
        return [
            _ctrl_prefill_f32(inputs[j], messages[:, j],
                              getattr(layer, f"_ctrl_{nm}_down{suf}"),
                              getattr(layer, f"_ctrl_{nm}_gain{suf}"),
                              getattr(layer, f"_ctrl_{nm}_forget{suf}"), eps)
            for j, nm in enumerate(("q", "k", "v"))
        ]
    c0 = inputs[0] if inputs[0].stride(-1) == 1 else inputs[0].contiguous()
    c1 = inputs[1] if inputs[1].stride(-1) == 1 else inputs[1].contiguous()
    c2 = inputs[2] if inputs[2].stride(-1) == 1 else inputs[2].contiguous()
    msg = messages if messages.is_contiguous() else messages.contiguous()
    g_ws = _scratch(dev)["g_ws"]
    if g_ws.numel() < 3 * T * 64:
        g_ws = torch.empty(3 * T * 64, dtype=torch.float32, device=dev)
    o0 = torch.empty((T, D), dtype=torch.float32, device=dev)
    o1 = torch.empty((T, D), dtype=torch.float32, device=dev)
    o2 = torch.empty((T, D), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_ctrl_fused(
        3, 1 if use_bf16 else 0,
        c0.data_ptr(), c1.data_ptr(), c2.data_ptr(), msg.data_ptr(),
        getattr(layer, f"_ctrl_q_down{suf}").data_ptr(),
        getattr(layer, f"_ctrl_k_down{suf}").data_ptr(),
        getattr(layer, f"_ctrl_v_down{suf}").data_ptr(),
        getattr(layer, f"_ctrl_q_gain{suf}").data_ptr(),
        getattr(layer, f"_ctrl_k_gain{suf}").data_ptr(),
        getattr(layer, f"_ctrl_v_gain{suf}").data_ptr(),
        getattr(layer, f"_ctrl_q_forget{suf}").data_ptr(),
        getattr(layer, f"_ctrl_k_forget{suf}").data_ptr(),
        getattr(layer, f"_ctrl_v_forget{suf}").data_ptr(),
        g_ws.data_ptr(), o0.data_ptr(), o1.data_ptr(), o2.data_ptr(),
        T, c0.stride(0), c1.stride(0), c2.stride(0), msg.stride(0), 0, float(eps), stream,
    ), "ctrl_fused_qkv")
    return [o0, o1, o2]


def ctrl_fused_ffn(cur: torch.Tensor, messages: torch.Tensor, layer, eps: float = 1e-6) -> torch.Tensor:
    """Fused FFN loop controller (weight-reusing CUDA for T<=32, fast GEMM for T>32)."""
    T, D = cur.shape
    dev = cur.device
    use_bf16 = _ctrl_use_bf16(dev)
    _ensure_ctrl_weights(layer, use_bf16)
    suf = "_bf16" if use_bf16 else "_f32"
    if T > 32:
        return _ctrl_prefill_f32(cur, messages[:, 3],
                                 getattr(layer, f"_ctrl_ffn_down{suf}"),
                                 getattr(layer, f"_ctrl_ffn_gain{suf}"),
                                 getattr(layer, f"_ctrl_ffn_forget{suf}"), eps)
    c0 = cur if cur.stride(-1) == 1 else cur.contiguous()
    msg = messages if messages.is_contiguous() else messages.contiguous()
    g_ws = _scratch(dev)["g_ws"]
    if g_ws.numel() < T * 64:
        g_ws = torch.empty(T * 64, dtype=torch.float32, device=dev)
    out = torch.empty((T, D), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_ctrl_fused(
        1, 1 if use_bf16 else 0,
        c0.data_ptr(), c0.data_ptr(), c0.data_ptr(), msg.data_ptr(),
        getattr(layer, f"_ctrl_ffn_down{suf}").data_ptr(), None, None,
        getattr(layer, f"_ctrl_ffn_gain{suf}").data_ptr(), None, None,
        getattr(layer, f"_ctrl_ffn_forget{suf}").data_ptr(), None, None,
        g_ws.data_ptr(), out.data_ptr(), None, None,
        T, c0.stride(0), c0.stride(0), c0.stride(0), msg.stride(0), 3, float(eps), stream,
    ), "ctrl_fused_ffn")
    return out


def mix_fused(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Single-launch depth mix for D=2304, S<=8, nq<=4."""
    states = [b if (b.dtype == torch.float32 and b.stride(-1) == 1) else b.float().contiguous() for b in blocks]
    c = cur if (cur.dtype == torch.float32 and cur.stride(-1) == 1) else cur.float().contiguous()
    states.append(c)
    S = len(states)
    T, D = c.shape
    q = query if (query.dtype == torch.float32 and query.is_contiguous()) else query.float().contiguous()
    nq = q.shape[0]
    dev = c.device
    out = torch.empty((T, nq, D), dtype=torch.float32, device=dev)
    ptrs = (ctypes.c_void_p * S)(*(s.data_ptr() for s in states))
    strides = (ctypes.c_int * S)(*(s.stride(0) for s in states))
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_mix_fused(ptrs, strides, S, q.data_ptr(), nq, out.data_ptr(), T, stream), "mix_fused")
    return out


def _h_f32_out(h_f32, T: int, D: int, dev):
    """An optional caller buffer for the float32 normed rows: [T, D] float32, contiguous, on the input's device."""
    if (h_f32.dtype != torch.float32 or tuple(h_f32.shape) != (T, D) or not h_f32.is_contiguous()
            or h_f32.device != dev):
        raise ValueError(f"h_f32 must be a contiguous float32 [{T}, {D}] tensor on {dev}")
    return h_f32


def rms_pair_route(x: torch.Tensor, norm_w: torch.Tensor, eps: float,
                   router: torch.Tensor, bias: torch.Tensor | None, w_scale: float,
                   k_eff: int = 8, prune_ratio: float = 0.0, k_min: int = 8,
                   h_f32: torch.Tensor | None = None,
                   out_dtype: torch.dtype = torch.bfloat16):
    """Fused rms_pair + router GEMV + sigmoid + exact topk-8 (or CUDA-fused pruned top-k) for T<=32, D=2304, E=128.
    h_f32: optional [T, 2304] float32 output of the normed rows (the router's input; the Inkling compensators read
    them); without it they go to a per-device scratch buffer."""
    T, D = x.shape
    dev = x.device
    sc = _scratch(dev)
    hf = sc["h_f32"] if h_f32 is None else _h_f32_out(h_f32, T, D, dev)
    xin = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    nw = norm_w if (norm_w.dtype == torch.float32 and norm_w.is_contiguous()) else norm_w.float().contiguous()
    rw = router if (router.dtype == torch.float32 and router.is_contiguous()) else router.float().contiguous()
    bw = None if bias is None else (bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous())
    is_f16 = out_dtype == torch.float16
    h_16 = torch.empty((T, D), dtype=torch.float16 if is_f16 else torch.bfloat16, device=dev)
    ids = torch.empty((T, k_eff), dtype=torch.int32, device=dev)
    weights = torch.empty((T, k_eff), dtype=torch.float32, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    if k_eff == 8 and prune_ratio <= 0.0:
        fn = lib.inkling_rms_pair_route_f16 if is_f16 else lib.inkling_rms_pair_route
        _check(fn(
            xin.data_ptr(), nw.data_ptr(), xin.stride(0), float(eps),
            rw.data_ptr(), None if bw is None else bw.data_ptr(), float(w_scale),
            hf.data_ptr(), h_16.data_ptr(), sc["probs"].data_ptr(), sc["sel"].data_ptr(),
            ids.data_ptr(), weights.data_ptr(), T, stream,
        ), "rms_pair_route")
    else:
        fn = lib.inkling_rms_pair_route_pruned_f16 if is_f16 else lib.inkling_rms_pair_route_pruned
        _check(fn(
            xin.data_ptr(), nw.data_ptr(), xin.stride(0), float(eps),
            rw.data_ptr(), None if bw is None else bw.data_ptr(), float(w_scale),
            hf.data_ptr(), h_16.data_ptr(), sc["probs"].data_ptr(), sc["sel"].data_ptr(),
            ids.data_ptr(), weights.data_ptr(), T, int(k_eff), float(prune_ratio), int(k_min), stream,
        ), "rms_pair_route_pruned")
    return h_16, ids, weights


def gate_attn_cuda(att: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    T = gate.shape[0]
    dev = gate.device
    is_f16 = gate.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    a = att.reshape(T, -1)
    if not a.is_contiguous() or a.dtype not in (target_dt, torch.float32):
        a = a.float().contiguous()
    g = gate if (gate.dtype == target_dt and gate.is_contiguous()) else gate.to(target_dt).contiguous()
    out = torch.empty((T, 3072), dtype=target_dt, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_gate_attn_f16 if is_f16 else lib.inkling_gate_attn
    _check(fn(
        a.data_ptr(), 1 if a.dtype == target_dt else 0, g.data_ptr(), out.data_ptr(), T, stream
    ), "gate_attn")
    return out


def rms_pair_route_prefill(x: torch.Tensor, norm_w: torch.Tensor, eps: float,
                           router: torch.Tensor, bias: torch.Tensor | None, w_scale: float,
                           k_eff: int = 8, prune_ratio: float = 0.0, k_min: int = 8,
                           h_f32: torch.Tensor | None = None,
                           out_dtype: torch.dtype = torch.bfloat16):
    """Exact-FP32 fused rms_pair + cuBLAS FP32 router mm + warp top-k for prefill (T > 24, D=2304, E=128).
    h_f32: optional [T, 2304] float32 output of the normed rows (as rms_pair_route)."""
    T, D = x.shape
    dev = x.device
    xin = x if (x.dtype == torch.float32 and x.stride(-1) == 1) else x.float().contiguous()
    nw = norm_w if (norm_w.dtype == torch.float32 and norm_w.is_contiguous()) else norm_w.float().contiguous()
    rw = router if (router.dtype == torch.float32 and router.is_contiguous()) else router.float().contiguous()
    bw = None if bias is None else (bias if (bias.dtype == torch.float32 and bias.is_contiguous()) else bias.float().contiguous())
    h_f32 = torch.empty((T, D), dtype=torch.float32, device=dev) if h_f32 is None else _h_f32_out(h_f32, T, D, dev)
    is_f16 = out_dtype == torch.float16
    h_16 = torch.empty((T, D), dtype=torch.float16 if is_f16 else torch.bfloat16, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_rms_pair_2304_f16 if is_f16 else lib.inkling_rms_pair_2304
    _check(fn(
        xin.data_ptr(), nw.data_ptr(), int(xin.stride(0)), float(eps),
        h_f32.data_ptr(), h_16.data_ptr(), T, stream,
    ), "rms_pair_2304")
    logits = torch.mm(h_f32, rw.t())
    ids = torch.empty((T, k_eff), dtype=torch.int32, device=dev)
    weights = torch.empty((T, k_eff), dtype=torch.float32, device=dev)
    if k_eff == 8 and prune_ratio <= 0.0:
        _check(lib.inkling_router_logits_topk8_128(
            logits.data_ptr(), None if bw is None else bw.data_ptr(), float(w_scale),
            ids.data_ptr(), weights.data_ptr(), T, stream,
        ), "router_logits_topk8_128")
    else:
        _check(lib.inkling_router_logits_topk_pruned_128(
            logits.data_ptr(), None if bw is None else bw.data_ptr(), float(w_scale),
            ids.data_ptr(), weights.data_ptr(), T, int(k_eff), float(prune_ratio), int(k_min), stream,
        ), "router_logits_topk_pruned_128")
    return h_16, ids, weights


def markov_gru_step_256(
    prev_ids: torch.Tensor,
    tok_emb: torch.Tensor,
    state_in: torch.Tensor,
    w_dyn: torch.Tensor,
    static_i: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused DSpark Markov GRU step (rank=256): returns (new_state [B,256] f32, readout [B,256] bf16/fp16)."""
    B = state_in.shape[0]
    dev = state_in.device
    pid = prev_ids if prev_ids.is_contiguous() else prev_ids.contiguous()
    if pid.dtype not in (torch.int32, torch.int64):
        pid = pid.to(torch.int64)
    st_in = state_in if (state_in.dtype == torch.float32 and state_in.is_contiguous()) else state_in.float().contiguous()
    stc = static_i if (static_i.dtype == torch.float32 and static_i.stride(-1) == 1) else static_i.float().contiguous()
    is_f16 = tok_emb.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    te = tok_emb if (tok_emb.dtype == target_dt and tok_emb.is_contiguous()) else tok_emb.to(target_dt).contiguous()
    wd = w_dyn if (w_dyn.dtype == target_dt and w_dyn.is_contiguous()) else w_dyn.to(target_dt).contiguous()
    state_out = torch.empty((B, 256), dtype=torch.float32, device=dev)
    readout_out = torch.empty((B, 256), dtype=target_dt, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_markov_gru_step_256_f16 if is_f16 else lib.inkling_markov_gru_step_256
    _check(fn(
        pid.data_ptr(), 1 if pid.dtype == torch.int64 else 0,
        te.data_ptr(), st_in.data_ptr(), wd.data_ptr(), stc.data_ptr(),
        state_out.data_ptr(), readout_out.data_ptr(), B, int(stc.stride(0)), stream,
    ), "markov_gru_step_256")
    return state_out, readout_out


def fill_rows_neginf(buf: torch.Tensor, idx_map: torch.Tensor, B: int, steps: int) -> None:
    """Clear buf[idx_map[0..B-1], 0..steps-1, :] to -inf (CUDA-graph safe)."""
    dev = buf.device
    im = idx_map if (idx_map.dtype == torch.int32 and idx_map.is_contiguous()) else idx_map.to(torch.int32).contiguous()
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    _check(lib.inkling_fill_rows_neginf(
        buf.data_ptr(), im.data_ptr(), int(B), int(steps), int(buf.shape[2]),
        int(buf.stride(0)), int(buf.stride(1)), stream,
    ), "fill_rows_neginf")


def markov_topk_gather_sample(
    readout: torch.Tensor,
    base_vals: torch.Tensor,
    cand_ids: torch.Tensor,
    w_q4: torch.Tensor,
    w_s: torch.Tensor,
    folded_bias: torch.Tensor | None,
    draft_logits: torch.Tensor | None,
    idx_map: torch.Tensor,
    temps: torch.Tensor,
    seeds: torch.Tensor,
    sample_pos: torch.Tensor,
    step_col: int,
    softcap: float,
    draft_temp_scale: float = 1.0,
) -> torch.Tensor:
    """Fused Q4 Top-K Markov gather + softcap + draft_logits scatter + exact Gumbel/greedy sample."""
    B, K_cand = cand_ids.shape
    dev = readout.device
    is_f16 = w_s.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    ro = readout if (readout.dtype == target_dt and readout.is_contiguous()) else readout.to(target_dt).contiguous()
    bv = base_vals if (base_vals.dtype in (target_dt, torch.float32) and base_vals.stride(-1) == 1) else base_vals.float().contiguous()
    ci = cand_ids if (cand_ids.dtype in (torch.int32, torch.int64) and cand_ids.stride(-1) == 1) else cand_ids.to(torch.int64).contiguous()
    im = idx_map if (idx_map.dtype == torch.int32 and idx_map.is_contiguous()) else idx_map.to(torch.int32).contiguous()
    tp = temps if (temps.dtype == torch.float32 and temps.is_contiguous()) else temps.float().contiguous()
    sd = seeds if (seeds.dtype == torch.int64 and seeds.is_contiguous()) else seeds.to(torch.int64).contiguous()
    sp = sample_pos if (sample_pos.dtype == torch.int64 and sample_pos.is_contiguous()) else sample_pos.to(torch.int64).contiguous()
    out_tok = torch.empty((B,), dtype=torch.int64, device=dev)
    dl_ptr = draft_logits.data_ptr() if draft_logits is not None else None
    dl_s0 = int(draft_logits.stride(0)) if draft_logits is not None else 0
    dl_s1 = int(draft_logits.stride(1)) if draft_logits is not None else 0
    fb_ptr = folded_bias.data_ptr() if folded_bias is not None else None
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_markov_topk_gather_sample_f16 if is_f16 else lib.inkling_markov_topk_gather_sample
    _check(fn(
        ro.data_ptr(), bv.data_ptr(), 1 if bv.dtype == target_dt else 0,
        ci.data_ptr(), 1 if ci.dtype == torch.int64 else 0,
        w_q4.data_ptr(), w_s.data_ptr(), fb_ptr, dl_ptr,
        im.data_ptr(), tp.data_ptr(), sd.data_ptr(), sp.data_ptr(), out_tok.data_ptr(),
        int(B), int(K_cand), int(bv.stride(0)), int(ci.stride(0)),
        dl_s0, dl_s1, int(step_col), float(softcap or 0.0), float(draft_temp_scale), stream,
    ), "markov_topk_gather_sample")
    return out_tok


def flash_draft_local_g3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    block_table: torch.Tensor,
    cache: torch.Tensor,
    window: int,
    block_length: int,
) -> torch.Tensor:
    """Split-K paged non-causal BF16/FP16 draft attention for GQA=3, D=128, 1<=bl<=8 (zero KV copy)."""
    rows, heads, dim = q.shape
    Hkv = k.shape[1]
    bl = int(block_length)
    B = rows // bl
    page_size = int(cache.shape[2])
    dev = q.device
    is_f16 = cache.dtype == torch.float16
    target_dt = torch.float16 if is_f16 else torch.bfloat16
    qc = q if (q.dtype == target_dt and q.stride(2) == 1) else q.to(target_dt).contiguous()
    kc = k if (k.dtype == target_dt and k.stride(2) == 1) else k.to(target_dt).contiguous()
    vc = v if (v.dtype == target_dt and v.stride(2) == 1) else v.to(target_dt).contiguous()
    pos = positions if positions.dtype in (torch.int32, torch.int64) else positions.to(torch.int64)
    bt = block_table if (block_table.dtype == torch.int32 and block_table.stride(1) == 1) else block_table.to(torch.int32).contiguous()
    sm = torch.cuda.get_device_properties(dev).multi_processor_count
    target_ctas = max(sm * 3, 256)
    max_by_win = max(1, (int(window) + 63) // 64)
    num_splits = max(1, min(32, max_by_win, (target_ctas + B * Hkv - 1) // (B * Hkv)))
    part_m = torch.empty((B, Hkv, bl * 3, num_splits), dtype=torch.float32, device=dev)
    part_l = torch.empty((B, Hkv, bl * 3, num_splits), dtype=torch.float32, device=dev)
    part_o = torch.empty((B, Hkv, bl * 3, num_splits, 128), dtype=torch.float32, device=dev)
    out = torch.empty((rows, heads * dim), dtype=target_dt, device=dev)
    lib = library(dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    fn = lib.inkling_flash_draft_local_g3_f16 if is_f16 else lib.inkling_flash_draft_local_g3
    _check(fn(
        qc.data_ptr(), kc.data_ptr(), vc.data_ptr(),
        pos.data_ptr(), 1 if pos.dtype == torch.int64 else 0,
        bt.data_ptr(), cache.data_ptr(),
        part_m.data_ptr(), part_l.data_ptr(), part_o.data_ptr(), out.data_ptr(),
        int(B), int(Hkv), bl, int(window), page_size, int(num_splits),
        int(qc.stride(0)), int(qc.stride(1)),
        int(kc.stride(0)), int(kc.stride(1)),
        int(vc.stride(0)), int(vc.stride(1)),
        int(pos.stride(0)), int(bt.stride(0)),
        int(cache.stride(0)), int(cache.stride(1)), int(cache.stride(2)),
        stream,
    ), "flash_draft_local_g3")
    return out
