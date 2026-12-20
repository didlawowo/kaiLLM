# SPDX-License-Identifier: Apache-2.0
"""ITQ routed experts (codec itq-moe v1; v2 adds native NVFP4 experts) as an Inkling MoE stage.

W_e = diag(pass_p,e) diag(pos_e) diag(sv) R_out (wscale_e T_e) R_in diag(su) diag(pis_e).  Run time, no host
synchronisation on the GPU:

  decode (<= DECODE_ROWS routed rows): itq_prep_rows (rotation + int8 per 32, once per token when the slots share the
      input) -> itq_moe_gemv_all (dp4a GEMV per routed row, expert and its format read on the device, every format in
      one launch; KAILLM_ITQ_MOE_ONE_LAUNCH=0: one launch per format code present) -> itq_post (R_out, sv)
      -> per-expert / per-pass output scales;
  prefill: itq_prep (rotated BF16 rows) -> itq_decode_i8 of every expert into a bounded int8 workspace (the raw table
      values, no scales) -> Triton grouped GEMM (tokens sorted by expert, x wscale_e) -> itq_post -> scales.

Blackwell paths (inkling/blackwell.py; compute capability 12.0 by default, main's paths above otherwise):
  decode: itq_prep_rows_fast -> itq_moe_gemv_sk2 (<= 8 routed rows, intra-CTA split-K) or itq_moe_gemv_all_pdl;
  prefill: itq_prep_blk128_i8 (rotated per-128 int8 rows) -> single-launch 128B-coalesced int8 decode into a shared
      workspace -> INT8 Tensor Core grouped GEMM (tokens sorted by expert, x wscale_e) -> itq_post -> scales;
  fused stage pairs (v1 stages): gate_up -> fused post+pos+SITU+prep -> down -> fused post+pos+combine.

CPU (tests): the FP32 oracle per expert (yaqa_gguf.itq_moe_expert / reconstruct_itq).
"""

from __future__ import annotations

import ctypes
import os

import torch

from . import blackwell

# routed rows up to which the GEMV path runs: every decode batch the server captures (32 sequences x 8 experts = 256
# rows) and up to 64 sequences; above it (prefill) every expert is decoded once into the int8 workspace
DECODE_ROWS = int(os.getenv("KAILLM_ITQ_MOE_DECODE_ROWS", "512"))
# decode GEMV: every format of a tensor in one launch (0: one launch per format code present, the earlier path)
ONE_LAUNCH = os.getenv("KAILLM_ITQ_MOE_ONE_LAUNCH", "1") == "1"
# the stage epilogues' scale gathers / multiplies (and the hybrid NVFP4 merge) as one compiled glue kernel each
# (inkling/glue.py, KAILLM_INKLING_COMPILE; bitwise equal to the eager ops): KAILLM_ITQ_GLUE=1 / 0, default on sm_86
# (RTX 3060, chimachima 6.5 GB: decode B1 47.8 -> 48.9 tok/s, prefill 2,048 tokens 727 -> 806; card set bit-identical)


def _itq_glue(device) -> bool:
    from ..triton.fused_moe.new_types import sm86_default
    return sm86_default("KAILLM_ITQ_GLUE", 1, device) > 0


# prefill grouped GEMM tiles (see _run_prefill): routed rows from which the large tiles are used (RTX 3060, chimachima
# 6.5 GB: prefill 2,048 tokens 690 -> 727 tok/s, 512 level; card set bit-identical); 0: off
PREFILL_TILE_ROWS = 4096          # sm_86 default (KAILLM_ITQ_PREFILL_TILE_ROWS overrides; other GPUs: 0 until measured)
_WORKSPACE: dict = {}
_HYBRID_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_hybrid_stream(dev: torch.device) -> torch.cuda.Stream:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s = _HYBRID_STREAMS.get(idx)
    if s is None:
        s = _HYBRID_STREAMS[idx] = torch.cuda.Stream(device=dev)
    return s


def _use_hybrid_stream(dev: torch.device) -> bool:
    env = os.getenv("KAILLM_ITQ_HYBRID_STREAM")
    if env is not None:
        return env != "0"
    if blackwell.is_turing(dev):
        return False
    # On 68-SM RTX 3080 / 20-SM RTX 3050, side-stream sync hurts hybrid ITQ+NVFP4 by 13-24%;
    # on 82-SM RTX 3090, side-stream overlap wins +11.4%-13.8% across T=1..32!
    return (not blackwell.is_ampere(dev)) or (blackwell.sm_count(dev) >= 80)


def _default_prefill_mode(dev: torch.device) -> str:
    env = os.getenv("KAILLM_ITQ_PREFILL_MODE")
    if env is not None:
        return env
    # On Turing sm_75 (RTX 2060 / GTX 1660 Super), native FP16 prefill avoids BF16 emulation and
    # INT8 activation quantization loss while dispatching FP16 TC on RTX 2060 and cuBLAS on GTX 1660.
    if blackwell.is_turing(dev):
        return "fp16"
    # On Ampere sm_86 exact mode, BF16 ITQ prefill cuts per-layer numerical error 174x (0.007% vs 1.22%),
    # saves ~36 MiB peak VRAM (no int8 quant scratch), and stays within ~4% of int8_128 (1477 vs 1538 tok/s).
    if blackwell.is_ampere(dev) and blackwell.trust_me_bro_level() == 0:
        return "bf16"
    return "int8_128"


def _itq_x_dtype(xin: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return (tensor, dtype_code) for itq_prep*: 0=fp32, 1=bf16, 2=fp16."""
    if xin.dtype == torch.bfloat16:
        return xin, 1
    if xin.dtype == torch.float16:
        return xin, 2
    if xin.dtype == torch.float32:
        return xin, 0
    return xin.float(), 0


def _lut_neg_safe(lut: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Index a 1-D expert lookup table safely when pruned slots have id == -1."""
    out = lut[ids.clamp_min(0).long()]
    return torch.where(ids >= 0, out, torch.full_like(out, -1))


def _block(kind: str, width: int) -> int:
    return width if kind == "fwht" else int(kind[5:])


def _pack_table(t8: torch.Tensor, V: int) -> torch.Tensor:
    t = t8.to(torch.int32) & 0xFF
    if V == 4:
        return t[:, 0] | (t[:, 1] << 8) | (t[:, 2] << 16) | (t[:, 3] << 24)
    return t[:, 0] | (t[:, 1] << 8)


def _lib(device):
    from ..quantization import itq
    lib = itq.library(device)
    if not getattr(lib, "_inkling_moe", False):
        p, i = ctypes.c_void_p, ctypes.c_int
        f = ctypes.c_float
        lib.itq_moe_gemv.argtypes = [p, p, p, p, p, i, i, p, p, p, i, p, i, i, i, i, p]
        lib.itq_moe_gemv.restype = i
        lib.itq_prep_rows.argtypes = [p, i, p, p, p, p, i, i, i, i, i, p]
        lib.itq_prep_rows.restype = i
        lib.itq_moe_gemv_all.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, p]
        lib.itq_moe_gemv_all.restype = i
        lib.itq_prep_rows_fast.argtypes = [p, i, p, p, p, p, i, i, i, i, i, p]
        lib.itq_prep_rows_fast.restype = i
        lib.itq_moe_gemv_all_pdl.argtypes = [p, p, p, p, p, i, i, p, p, p, p, i, p, i, i, i, p]
        lib.itq_moe_gemv_all_pdl.restype = i
        lib.itq_decode_i8_all.argtypes = [p, p, p, p, p, p, i, i, i, p]
        lib.itq_decode_i8_all.restype = i
        lib.itq_prep_blk128_i8.argtypes = [p, i, p, p, p, p, i, i, i, i, p]
        lib.itq_prep_blk128_i8.restype = i
        lib.itq_prep_fast_bf16.argtypes = [p, i, p, p, p, i, i, i, i, p]
        lib.itq_prep_fast_bf16.restype = i
        lib.itq_prep_fast_f16.argtypes = [p, i, p, p, p, i, i, i, i, p]
        lib.itq_prep_fast_f16.restype = i
        lib.itq_moe_post_situ_prep.argtypes = [p, p, p, p, p, p, p, f, f, i, i, p]
        lib.itq_moe_post_situ_prep.restype = i
        lib.itq_moe_post_combine.argtypes = [p, p, p, p, p, p, i, p]
        lib.itq_moe_post_combine.restype = i
        lib._inkling_moe = True
    return lib


def _check(code, what):
    if code:
        raise RuntimeError(f"ITQ MoE {what} launch failed with CUDA error {code}")


class ITQExpertStage:
    """One itq-moe tensor: run(x, ids, shared, pass_index) -> float32 [T * k, m]."""

    def __init__(self, descriptor, components, device):
        from .. import yaqa_gguf as yg
        self.descriptor = descriptor
        E, m, n = descriptor["shape"]
        self.E, self.m, self.n = E, m, n
        self.formats = yg.itq_moe_formats(descriptor)
        offsets = yg.itq_moe_offsets(descriptor)
        self.block_in = _block(descriptor["rotation_in"], n)
        self.block_out = _block(descriptor["rotation_out"], m)
        dev = torch.device(device)
        self.device = dev
        self.components = components if dev.type == "cpu" else None       # CPU oracle path
        stream = components["stream"].reshape(-1).view(torch.uint8)
        pad = (-stream.numel()) % 4
        if pad:
            stream = torch.cat([stream, stream.new_zeros(pad)])
        self.words = stream.view(torch.int32).to(dev)
        self.word_off_host = [o // 4 for o in offsets[:-1]]
        self.woff = torch.tensor(self.word_off_host, dtype=torch.int64, device=dev)
        # kernel format code per expert (itq_kernels.cu fmt_*); 0 = an NVFP4 expert (version 2), skipped by the kernels
        self.codes_host = [0 if V == 0 else (bps if V == 4 else 32 + bps) for V, bps in self.formats]
        self.V_host = [V for V, _ in self.formats]
        self.fmt = torch.tensor(self.codes_host, dtype=torch.int32, device=dev)
        self.present = sorted({(c, V) for c, V in zip(self.codes_host, self.V_host) if V})
        self.wscale = components["wscale"].reshape(-1).float().to(dev)
        self.su = components["su"].to(torch.int8).to(dev)
        self.sv = components["sv"].to(torch.int8).to(dev)
        self.per_expert_su = self.su.dim() == 2
        self.per_expert_sv = self.sv.dim() == 2
        self._su_kernel = torch.ones((n,), dtype=torch.int8, device=dev) if self.per_expert_su else self.su
        self._sv_kernel = torch.ones((m,), dtype=torch.int8, device=dev) if self.per_expert_sv else self.sv
        self.tables = {V: _pack_table(components[f"table_v{V}"], V).contiguous().to(dev)
                       for V in sorted(set(self.V_host)) if V}
        # hybrid NVFP4 experts (itq-moe version 2): the stock NVFP4 stage over their compact bytes + a slot table
        self.nv_experts = yg.itq_moe_nvfp4_experts(descriptor)
        self.nv_stage = None
        if self.nv_experts:
            from .ggml_types import NVFP4
            from .moe import ExpertStage
            rb = yg.itq_moe_nvfp4_row_bytes(n)
            data = components["nvfp4"].reshape(-1).view(torch.uint8).reshape(len(self.nv_experts), m, rb)
            self.nv_stage = ExpertStage(NVFP4, data, m, n, None).to(dev)
            slot = torch.full((E,), -1, dtype=torch.int32)
            slot[torch.tensor(self.nv_experts)] = torch.arange(len(self.nv_experts), dtype=torch.int32)
            self.nv_slot = slot.to(dev)
            self.nv_is = (slot >= 0).to(dev)
            self.nv_is_u8 = self.nv_is.to(torch.uint8).contiguous()
            self.itq_id_lut = torch.where(
                self.nv_is,
                torch.full((E,), -1, dtype=torch.int32, device=dev),
                torch.arange(E, dtype=torch.int32, device=dev),
            ).contiguous()
        else:
            self.nv_is_u8 = None
            self.itq_id_lut = None
        pis = components.get("post_input_scale")
        self.pis = None if pis is None else pis.float().to(dev)
        pos = components.get("post_output_scale")
        self.pos = None if pos is None else pos.float().to(dev)
        ps = components.get("pass_output_scale")
        self.pass_scale = None if ps is None else ps.float().to(dev)
        self.allow_negative_ids = False
        self._dense: dict = {}

    @property
    def rows(self) -> int:
        return self.m

    # ---- CPU oracle (tests) ------------------------------------------------------------------------------------
    def _expert(self, e):
        if e not in self._dense and e in self.nv_experts:
            from .. import yaqa_gguf as yg
            from .ggml_types import NVFP4, dequantize
            w = dequantize(yg.itq_moe_nvfp4_bytes(self.descriptor, self.components, e), NVFP4).double()
            self._dense[e] = (w * self.components["wscale"].reshape(-1)[e].double()).float()
        if e not in self._dense:
            from .. import yaqa_gguf as yg
            sub, comps = yg.itq_moe_expert(self.descriptor, self.components, e)
            comps = {k: v for k, v in comps.items() if k not in ("post_output_scale",)}   # applied in run()
            if "post_input_scale" in comps and comps["post_input_scale"].dim() == 1 and self.pis is not None \
                    and self.pis.dim() == 2:
                comps.pop("post_input_scale")
            self._dense[e] = yg.reconstruct_itq(sub, comps)
        return self._dense[e]

    def _run_cpu(self, x, ids, shared):
        flat = ids.reshape(-1)
        k = ids.shape[1]
        out = torch.zeros(flat.numel(), self.m, dtype=torch.float32)
        xin = x.float()
        for e in flat.unique().tolist():
            if e < 0:
                continue
            sel = (flat == e).nonzero(as_tuple=True)[0]
            rows = xin[sel // k] if shared else xin[sel]
            if self.pis is not None and self.pis.dim() == 2 and e not in self.nv_experts:
                rows = rows * self.pis[e]                                    # NVFP4 experts: no input scale
            out[sel] = rows @ self._expert(e).t()
        return out

    # ---- GPU ---------------------------------------------------------------------------------------------------
    def _prepared_input(self, x, ids, shared):
        """(activations [rows, n] contiguous, pis pointer, effective_shared): per-expert input scales/signs folded."""
        if self.per_expert_su:
            flat = ids.reshape(-1).clamp_min(0).long()
            k = ids.shape[1]
            rows = x.float()[torch.arange(flat.numel(), device=x.device) // k] if shared else x.float()
            if self.pis is not None:
                scale = self.pis[flat] if self.pis.dim() == 2 else self.pis
                rows = rows * scale
            rows = rows * self.su[flat].float()
            return rows.contiguous(), None
        if self.pis is not None and self.pis.dim() == 2:
            if shared:
                raise ValueError("per-expert post_input_scale needs one activation row per slot (down projections)")
            return (x.float() * self.pis[ids.reshape(-1).clamp_min(0)]).contiguous(), None     # float32 rows: no extra rounding
        return x.contiguous(), (None if self.pis is None else self.pis.data_ptr())

    def _finish(self, y, ids, pass_index):
        """y float32 [R, m] in the rotated basis -> out float32 [R, m]."""
        lib = _lib(y.device)
        R = y.shape[0]
        out = torch.empty(R, self.m, dtype=torch.bfloat16, device=y.device)
        stream = torch.cuda.current_stream(y.device).cuda_stream
        # CUDA dim3.y limit is 65535; chunk post-rotation when R > 32768 (e.g. mbt=8192 -> R=65536).
        for r0 in range(0, R, 32768):
            rc = min(32768, R - r0)
            _check(lib.itq_post(y[r0].data_ptr(), self._sv_kernel.data_ptr(), None, None, out[r0].data_ptr(),
                                rc, self.m, self.m, self.m, self.block_out, stream), "post")
        ps = self.pass_scale[pass_index] if self.pass_scale is not None and pass_index is not None else None
        flat_raw = ids.reshape(-1)
        flat = flat_raw.clamp_min(0)
        if not self.per_expert_sv and _itq_glue(y.device):          # one compiled kernel (glue.itq_scales: the same ops in the same order)
            from . import glue as G
            res = G.itq_scales(out, self.pos, ps, flat)
            if self.allow_negative_ids:
                res = torch.where((flat_raw >= 0).unsqueeze(-1), res, torch.zeros_like(res))
            return res
        res = out.float()
        del out
        if self.per_expert_sv:
            for r0 in range(0, R, 8192):
                r1 = min(R, r0 + 8192)
                res[r0:r1].mul_(self.sv[flat[r0:r1]].float())
        # In-place chunked scaling avoids allocating two extra [R, m] FP32 tensors (saves >1 GiB at mbt=8192).
        if self.pos is not None:
            for r0 in range(0, R, 8192):
                r1 = min(R, r0 + 8192)
                res[r0:r1].mul_(self.pos[flat[r0:r1]])
        if ps is not None:
            for r0 in range(0, R, 8192):
                r1 = min(R, r0 + 8192)
                res[r0:r1].mul_(ps[flat[r0:r1]])
        if self.allow_negative_ids:
            res = torch.where((flat_raw >= 0).unsqueeze(-1), res, torch.zeros_like(res))
        return res

    def _decode_chunk_i8(self, dev, stream, e0: int, e1: int):
        from .iq_moe_cuda import get_shared_moe_workspace
        ec = e1 - e0
        w8 = get_shared_moe_workspace(dev, ec * self.m * self.n).view(torch.int8).view(ec, self.m, self.n)
        t4, t2 = self.tables.get(4), self.tables.get(2)
        woff_ptr = self.woff.data_ptr() + 8 * e0
        fmt_ptr = self.fmt.data_ptr() + 4 * e0
        if self.n % 128 == 0 and os.getenv("KAILLM_ITQ_DECODE_128B", "1") != "0":
            from . import itq_moe_fast
            flib = itq_moe_fast.library(dev)
            _check(flib.itq_decode_i8_all_128b(
                self.words.data_ptr(), woff_ptr, fmt_ptr,
                None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
                w8.data_ptr(), ec, self.m, self.n, stream,
            ), "decode_i8_all_128b")
            return w8
        lib = _lib(dev)
        _check(lib.itq_decode_i8_all(
            self.words.data_ptr(), woff_ptr, fmt_ptr,
            None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
            w8.data_ptr(), ec, self.m, self.n, stream,
        ), "decode_i8_all")
        return w8

    def _decode_all_i8(self, dev, stream):
        return self._decode_chunk_i8(dev, stream, 0, self.E)

    def _run_decode_gemv(self, xq, xs, rows_act, ids32, R, act_div, dev, stream, out=None):
        y = torch.empty(R, self.m, dtype=torch.float32, device=dev) if out is None else out
        if ONE_LAUNCH:
            t4, t2 = self.tables.get(4), self.tables.get(2)
            if R <= 8 and os.getenv("KAILLM_ITQ_GEMV_SK2", "1") != "0":
                from . import itq_moe_fast
                flib = itq_moe_fast.library(dev)
                use_sk4 = (
                    (R <= 6 or os.getenv("KAILLM_ITQ_GEMV_SK4", "0") == "1")
                    and self.n >= 1152
                    and os.getenv("KAILLM_ITQ_GEMV_SK4", "1") != "0"
                )
                fn = flib.itq_moe_gemv_sk4 if use_sk4 else flib.itq_moe_gemv_sk2
                _check(fn(self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(),
                          self.wscale.data_ptr(), ids32.data_ptr(), R, act_div,
                          None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
                          xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), self.m, self.n,
                          stream), "gemv_sk4" if use_sk4 else "gemv_sk2")
                return y
            if blackwell.is_gb10(dev):
                default_grp_r = "64"
            elif blackwell.is_turing(dev):
                default_grp_r = "64"
            elif blackwell.is_ampere(dev):
                default_grp_r = "96" if blackwell.sm_count(dev) >= 80 else "128"
            else:
                default_grp_r = "384"
            grouped_min_r = int(os.getenv("KAILLM_ITQ_GROUPED_MIN_R", default_grp_r))
            if grouped_min_r > 0 and R >= grouped_min_r and self.E <= 256 and not self.allow_negative_ids:
                from . import itq_moe_fast
                from .iq_cuda import build_grouped_tiles_small
                use_bm8 = R >= int(os.getenv("KAILLM_ITQ_GROUPED_BM8_MIN_R", "1024"))
                bm = 8 if use_bm8 else 4
                perm32, t0, t1, te = build_grouped_tiles_small(ids32, R, self.E, bm)
                flib = itq_moe_fast.library(dev)
                fn_g = flib.itq_moe_gemv_grouped_bm8 if use_bm8 else flib.itq_moe_gemv_grouped
                _check(fn_g(
                    self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(), self.wscale.data_ptr(),
                    perm32.data_ptr(), t0.data_ptr(), t1.data_ptr(), te.data_ptr(), int(te.shape[0]), act_div,
                    None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
                    xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), self.m, self.n, stream,
                ), "gemv_grouped_bm8" if use_bm8 else "gemv_grouped")
                return y
            from . import itq_moe_fast
            flib = itq_moe_fast.library(dev)
            pf = 4 if self.n >= 2304 else 2
            _check(flib.itq_moe_gemv_all_fast(self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(),
                                              self.wscale.data_ptr(), ids32.data_ptr(), R, act_div,
                                              None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
                                              xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), self.m, self.n, pf,
                                              stream), "gemv_all_fast")
            return y
        lib = _lib(dev)
        for code, V in self.present:
            _check(lib.itq_moe_gemv(self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(),
                                    self.wscale.data_ptr(), ids32.data_ptr(), R, act_div,
                                    self.tables[V].data_ptr(), xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(),
                                    self.m, self.n, code, 2, stream), "gemv")
        return y

    def run_raw_decode(self, x, ids, shared, out=None, ids32=None):
        lib = _lib(x.device)
        T, k = ids.shape
        R = T * k
        xin, pis_ptr = self._prepared_input(x, ids, shared)
        rows_act = xin.shape[0]
        dev = x.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        xq = torch.empty(rows_act * self.n // 4, dtype=torch.int32, device=dev)
        xs = torch.empty(rows_act * self.n // 32, dtype=torch.float32, device=dev)
        xin, x_code = _itq_x_dtype(xin)
        _check(lib.itq_prep_rows_fast(xin.data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(), xq.data_ptr(),
                                      xs.data_ptr(), rows_act, self.n, xin.stride(0), self.block_in, rows_act,
                                      stream), "prep_rows_fast")
        if ids32 is None:
            ids32 = ids.reshape(-1).to(torch.int32).contiguous()
        eff_shared = shared and not self.per_expert_su
        return self._run_decode_gemv(xq, xs, rows_act, ids32, R, k if eff_shared else 1, dev, stream, out=out)

    def _prefill_gemm(self, q_or_xr, xs, ids, shared, mode, w8=None):
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from .itq_moe_prefill import moe_dense_bf16_fast, moe_dense_fp16_fast, moe_dense_i8_blk128
        dev = q_or_xr.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        T, k = ids.shape
        R = T * k
        route = (ids if shared else ids.reshape(-1, 1)).to(torch.int32)
        block_m = 64 if (R > 4096 or (not blackwell.has_tensor_cores(dev) and R >= 2048)) else 32
        if self.nv_experts or self.allow_negative_ids or blackwell.trust_me_bro_level() >= 2:  # NVFP4 or pruned/sharded (-1) rows -> dummy expert, skipped
            route = torch.where(route < 0, torch.full_like(route, self.E), route)
            sorted_ids, expert_ids, _ = moe_align_block_size(route, block_m, self.E + 1)
            expert_ids = torch.where(expert_ids == self.E, torch.full_like(expert_ids, -1), expert_ids)
        else:
            sorted_ids, expert_ids, _ = moe_align_block_size(route, block_m, self.E)
        # On < 24 GiB GPUs (e.g. RTX 5080 / RTX 3080) or small-L2 GPUs (GB10 24 MiB L2, sm_86 5 MiB L2),
        # chunk expert decode so ITQ prefill stays L2-friendly (4 experts = 28 MiB max) and never OOMs.
        env_echunk = os.getenv("KAILLM_ITQ_PREFILL_E_CHUNK")
        total_mem = blackwell.total_memory_bytes(dev) or torch.cuda.get_device_properties(dev).total_memory
        low_vram = total_mem < 22 * (1024 ** 3)
        tight_vram = total_mem <= 12 * (1024 ** 3)
        small_l2 = (not blackwell.is_gb10(dev)) and (0 < blackwell.l2_cache_bytes(dev) <= 32 * (1024 ** 2))
        if w8 is None and self.E > 4 and (env_echunk is not None or (self.E * self.m * self.n > (200 << 20) and (low_vram or small_l2))):
            if env_echunk is not None:
                e_chunk = int(env_echunk)
            elif blackwell.is_ampere(dev) and total_mem > int(7.5 * (1024 ** 3)):
                if total_mem >= 20 * (1024 ** 3):
                    # RTX 3090 (24 GB, 6 MiB L2): 340 MiB workspace gives ec=64 (gate_up, 2 chunks) and
                    # ec=128 (down, 1 chunk) in the exact same 324 MiB buffer (+8.2% over ec=32).
                    cap_e = (340 << 20) // max(self.m * self.n, 1)
                    e_chunk = 128 if cap_e >= 128 else (64 if cap_e >= 64 else max(4, min(32, cap_e)))
                else:
                    # RTX 3080 (10 GB, 5 MiB L2): 85 MiB shared workspace gives ec=16 (gate_up) / ec=32 (down).
                    e_chunk = max(4, min(32, (85 << 20) // max(self.m * self.n, 1)))
            else:
                e_chunk = 4 if (small_l2 or tight_vram) else 32
            if e_chunk < self.E:
                out = torch.empty((R, self.m), device=dev, dtype=torch.float32)
                for e0 in range(0, self.E, e_chunk):
                    e1 = min(self.E, e0 + e_chunk)
                    w8_c = self._decode_chunk_i8(dev, stream, e0, e1)
                    eids_c = torch.where((expert_ids >= e0) & (expert_ids < e1), expert_ids - e0,
                                         torch.full_like(expert_ids, -1))
                    if mode == "int8_128":
                        moe_dense_i8_blk128(q_or_xr, xs, w8_c, self.wscale[e0:e1], sorted_ids, eids_c,
                                            self.m, k if shared else 1, R, block_m=block_m, out=out)
                    elif mode == "fp16":
                        moe_dense_fp16_fast(q_or_xr, w8_c, self.wscale[e0:e1], sorted_ids, eids_c,
                                            self.m, k if shared else 1, R, block_m=block_m, out=out)
                    else:
                        moe_dense_bf16_fast(q_or_xr, w8_c, self.wscale[e0:e1], sorted_ids, eids_c,
                                            self.m, k if shared else 1, R, block_m=block_m, out=out)
                return out
        if w8 is None:
            w8 = self._decode_all_i8(dev, stream)
        if mode == "int8_128":
            return moe_dense_i8_blk128(q_or_xr, xs, w8, self.wscale, sorted_ids, expert_ids,
                                       self.m, k if shared else 1, R, block_m=block_m)
        if mode == "fp16":
            return moe_dense_fp16_fast(q_or_xr, w8, self.wscale, sorted_ids, expert_ids,
                                       self.m, k if shared else 1, R, block_m=block_m)
        return moe_dense_bf16_fast(q_or_xr, w8, self.wscale, sorted_ids, expert_ids,
                                   self.m, k if shared else 1, R, block_m=block_m)

    def run_raw_prefill(self, x, ids, shared, mode=None):
        mode = mode or _default_prefill_mode(x.device)
        lib = _lib(x.device)
        dev = x.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        xin, pis_ptr = self._prepared_input(x, ids, shared)
        eff_shared = shared and not self.per_expert_su
        rows_act = xin.shape[0]
        xin, x_code = _itq_x_dtype(xin)
        if mode == "int8_128" and self.block_in in (128, 256) and self.n % 128 == 0:
            xq = torch.empty((rows_act, self.n), dtype=torch.int8, device=dev)
            xs = torch.empty((rows_act, self.n // 128), dtype=torch.float32, device=dev)
            for r0 in range(0, rows_act, 32768):
                rc = min(32768, rows_act - r0)
                _check(lib.itq_prep_blk128_i8(xin[r0].data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(),
                                              xq[r0].data_ptr(), xs[r0].data_ptr(), rc, self.n,
                                              xin.stride(0), self.block_in, stream), "prep_blk128_i8")
            return self._prefill_gemm(xq, xs, ids, eff_shared, "int8_128")
        if mode == "fp16":
            if self.block_in in (128, 256):
                xr = torch.empty(rows_act, self.n, dtype=torch.float16, device=dev)
                for r0 in range(0, rows_act, 32768):
                    rc = min(32768, rows_act - r0)
                    _check(lib.itq_prep_fast_f16(xin[r0].data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(),
                                                 xr[r0].data_ptr(), rc, self.n, xin.stride(0),
                                                 self.block_in, stream), "prep_fast_f16")
            else:
                xr_bf = torch.empty(rows_act, self.n, dtype=torch.bfloat16, device=dev)
                for r0 in range(0, rows_act, 32768):
                    rc = min(32768, rows_act - r0)
                    _check(lib.itq_prep(xin[r0].data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(), None, None,
                                        xr_bf[r0].data_ptr(), rc, self.n, xin.stride(0), self.block_in, 0, None, 0,
                                        stream), "prep")
                xr = xr_bf.to(torch.float16)
            return self._prefill_gemm(xr, None, ids, eff_shared, "fp16")
        xr = torch.empty(rows_act, self.n, dtype=torch.bfloat16, device=dev)
        if self.block_in in (128, 256):
            for r0 in range(0, rows_act, 32768):
                rc = min(32768, rows_act - r0)
                _check(lib.itq_prep_fast_bf16(xin[r0].data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(),
                                              xr[r0].data_ptr(), rc, self.n, xin.stride(0),
                                              self.block_in, stream), "prep_fast_bf16")
        else:
            for r0 in range(0, rows_act, 32768):
                rc = min(32768, rows_act - r0)
                _check(lib.itq_prep(xin[r0].data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(), None, None,
                                    xr[r0].data_ptr(), rc, self.n, xin.stride(0), self.block_in, 0, None, 0,
                                    stream), "prep")
        return self._prefill_gemm(xr, None, ids, eff_shared, "bf16")

    def _run_decode(self, x, ids, shared, pass_index):
        if blackwell.enabled(x):
            return self._finish(self.run_raw_decode(x, ids, shared), ids, pass_index)
        lib = _lib(x.device)
        T, k = ids.shape
        R = T * k
        xin, pis_ptr = self._prepared_input(x, ids, shared)
        eff_shared = shared and not self.per_expert_su
        rows_act = xin.shape[0]
        dev = x.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        xq = torch.empty(rows_act * self.n // 4, dtype=torch.int32, device=dev)
        xs = torch.empty(rows_act * self.n // 32, dtype=torch.float32, device=dev)
        xin, x_code = _itq_x_dtype(xin)
        _check(lib.itq_prep_rows(xin.data_ptr(), x_code, pis_ptr, self._su_kernel.data_ptr(), xq.data_ptr(), xs.data_ptr(),
                                 rows_act, self.n, xin.stride(0), self.block_in, rows_act, stream), "prep_rows")
        y = torch.empty(R, self.m, dtype=torch.float32, device=dev)
        ids32 = ids.reshape(-1).to(torch.int32).contiguous()
        if ONE_LAUNCH:
            t4, t2 = self.tables.get(4), self.tables.get(2)
            _check(lib.itq_moe_gemv_all(self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(),
                                        self.wscale.data_ptr(), ids32.data_ptr(), R, k if eff_shared else 1,
                                        None if t4 is None else t4.data_ptr(), None if t2 is None else t2.data_ptr(),
                                        xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(), self.m, self.n, 2,
                                        stream), "gemv_all")
            return self._finish(y, ids, pass_index)
        for code, V in self.present:
            _check(lib.itq_moe_gemv(self.words.data_ptr(), self.woff.data_ptr(), self.fmt.data_ptr(),
                                    self.wscale.data_ptr(), ids32.data_ptr(), R, k if eff_shared else 1,
                                    self.tables[V].data_ptr(), xq.data_ptr(), xs.data_ptr(), rows_act, y.data_ptr(),
                                    self.m, self.n, code, 2, stream), "gemv")
        return self._finish(y, ids, pass_index)

    def _run_prefill(self, x, ids, shared, pass_index):
        if blackwell.enabled(x):
            return self._finish(self.run_raw_prefill(x, ids, shared), ids, pass_index)
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from ..triton.fused_moe import new_types as N
        lib = _lib(x.device)
        T, k = ids.shape
        dev = x.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        xin, pis_ptr = self._prepared_input(x, ids, shared)
        eff_shared = shared and not self.per_expert_su
        rows_act = xin.shape[0]
        bf16 = 1 if xin.dtype == torch.bfloat16 else 0
        if xin.dtype not in (torch.bfloat16, torch.float32):
            xin, bf16 = xin.float(), 0
        xr = torch.empty(rows_act, self.n, dtype=torch.bfloat16, device=dev)
        for r0 in range(0, rows_act, 32768):
            rc = min(32768, rows_act - r0)
            _check(lib.itq_prep(xin[r0].data_ptr(), bf16, pis_ptr, self._su_kernel.data_ptr(), None, None,
                                xr[r0].data_ptr(), rc, self.n, xin.stride(0), self.block_in, 0, None, 0,
                                stream), "prep")
        key = (dev.index, self.E, self.m, self.n)
        w8 = _WORKSPACE.get(key)
        if w8 is None:
            w8 = _WORKSPACE[key] = torch.empty(self.E, self.m, self.n, dtype=torch.int8, device=dev)
        base = self.words.data_ptr()
        for e in range(self.E):
            if self.codes_host[e] == 0:                       # an NVFP4 expert: no trellis stream
                continue
            _check(lib.itq_decode_i8(base + 4 * self.word_off_host[e], self.tables[self.V_host[e]].data_ptr(),
                                     w8[e].data_ptr(), self.m, self.n, self.codes_host[e], stream), "decode_i8")
        route = ids if eff_shared else ids.reshape(-1, 1)
        route = route.to(torch.int32)
        # prefill-size calls (KAILLM_ITQ_PREFILL_TILE_ROWS routed rows and more): the grouped GEMM's 64-row M tile,
        # 128-wide N tile and 3-stage pipeline (launch shape only; outputs bit-identical); 0: the default tiles
        tile_rows = N.sm86_default("KAILLM_ITQ_PREFILL_TILE_ROWS", PREFILL_TILE_ROWS, dev)
        big = tile_rows > 0 and ids.numel() >= tile_rows
        bm = 64 if big else N.moe_block_m()
        if self.nv_experts or self.allow_negative_ids or blackwell.trust_me_bro_level() >= 2:  # NVFP4 or pruned/sharded (-1) rows -> dummy expert, skipped
            route = torch.where(route < 0, torch.full_like(route, self.E), route)
            sorted_ids, expert_ids, n_post = moe_align_block_size(route, bm, self.E + 1)
            expert_ids = torch.where(expert_ids == self.E, torch.full_like(expert_ids, -1), expert_ids)
        else:
            sorted_ids, expert_ids, n_post = moe_align_block_size(route, bm, self.E)
        y = N.moe_dense(xr, w8, sorted_ids, expert_ids, self.m, k if eff_shared else 1, rows_act, scale=self.wscale,
                        out_dtype=torch.float32, block_m=bm, block_n=128 if big else None, num_stages=3 if big else None)
        return self._finish(y, ids, pass_index)

    def run(self, x, ids, shared: bool, pass_index=None) -> torch.Tensor:
        if not x.is_cuda:
            out = self._run_cpu(x, ids, shared)
            flat = ids.reshape(-1)
            flat_safe = flat.clamp_min(0)
            if self.pos is not None:
                out = out * self.pos[flat_safe]
            if self.pass_scale is not None and pass_index is not None:
                out = out * self.pass_scale[pass_index][flat_safe]
            if bool((flat < 0).any()):
                out = torch.where((flat >= 0).unsqueeze(-1), out, torch.zeros_like(out))
            return out
        if self.nv_experts:
            return self._run_hybrid(x, ids, shared, pass_index)
        if ids.numel() <= DECODE_ROWS:
            return self._run_decode(x, ids, shared, pass_index)
        return self._run_prefill(x, ids, shared, pass_index)

    def _run_hybrid(self, x, ids, shared, pass_index):
        """ITQ + native NVFP4 experts (itq-moe version 2): ITQ rows through the ITQ path (NVFP4 rows' ids -1: skipped),
        NVFP4 rows through the stock NVFP4 kernels on slot ids (ITQ rows to a skipped dummy slot), merged on the device;
        NVFP4 rows x wscale, then post_output_scale, then pass_output_scale (float32)."""
        is_nv = (ids >= 0) & self.nv_is[ids.clamp_min(0).long()]         # [T, k]
        ids_itq = torch.where(is_nv, torch.full_like(ids, -1), ids)
        if ids.numel() <= DECODE_ROWS:
            y_itq = self._run_decode(x, ids_itq, shared, pass_index)
        else:
            y_itq = self._run_prefill(x, ids_itq, shared, pass_index)
        y_nv = self._run_nvfp4(x, ids, shared)
        flat = ids.reshape(-1).clamp_min(0).long()
        ps = self.pass_scale[pass_index] if self.pass_scale is not None and pass_index is not None else None
        if _itq_glue(x.device):          # one compiled kernel (glue.hybrid_merge: the same ops in the same order)
            from . import glue as G
            return G.hybrid_merge(y_itq, y_nv, self.wscale, self.pos, ps, flat, is_nv)
        y_nv = y_nv * self.wscale[flat][:, None]
        if self.pos is not None:
            y_nv = y_nv * self.pos[flat]
        if ps is not None:
            y_nv = y_nv * ps[flat]
        return torch.where(is_nv.reshape(-1, 1), y_nv, y_itq)

    def _run_nvfp4(self, x, ids, shared):
        """The NVFP4 experts' rows with kaiLLM's stock NVFP4 kernels (the GEMV or the grouped kernel, by call size, as
        ExpertStage.run picks them), other rows skipped.  -> float32 [T k, m]."""
        st = self.nv_stage
        slots = _lut_neg_safe(self.nv_slot, ids)                         # [T, k] int32, -1 for ITQ/pruned experts
        if getattr(st, "_gguf_moe_cuda", False) and x.is_cuda:
            return st.run(x, slots, shared)
        from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
        from ..triton.fused_moe import new_types as N
        from .ggml_types import NVFP4
        from .moe import GEMV_ROWS
        T, k = ids.shape
        xin = x if x.dtype in (torch.bfloat16, torch.float16) else x.to(torch.bfloat16)
        if NVFP4 in N.GEMV_TYPES and T * k <= min(GEMV_ROWS, N.gemv_rows(NVFP4)):
            return N.moe_new_type_gemv(xin.contiguous(), st.data, slots.reshape(-1).contiguous(), NVFP4, st.rows,
                                       k if shared else 1)
        En = st.E
        route = (slots if shared else slots.reshape(-1, 1)).to(torch.int32)
        route = torch.where(route < 0, torch.full_like(route, En), route)
        sorted_ids, expert_ids, n_post = moe_align_block_size(route, N.moe_block_m(), En + 1)
        expert_ids = torch.where(expert_ids == En, torch.full_like(expert_ids, -1), expert_ids)
        return N.moe_new_type(xin.contiguous(), st.data, sorted_ids, expert_ids, n_post, NVFP4, st.rows,
                              k if shared else 1, xin.shape[0], out_dtype=torch.float32)


def can_fuse_itq_pair(gu, dn, k: int, out_dtype) -> bool:
    return (
        isinstance(gu, ITQExpertStage) and isinstance(dn, ITQExpertStage)
        and not gu.per_expert_su and not gu.per_expert_sv
        and not dn.per_expert_su and not dn.per_expert_sv
        and bool(gu.present) and bool(dn.present)
        and (not gu.nv_experts or getattr(gu.nv_stage, "_gguf_moe_cuda", False))
        and (not dn.nv_experts or getattr(dn.nv_stage, "_gguf_moe_cuda", False))
        and 1 <= k <= 8 and out_dtype == torch.float32
        and gu.m == 2304 and gu.block_out == 256 and gu.pis is None and gu.pass_scale is None
        and (gu.pos is None or (gu.pos.dim() == 2 and gu.pos.shape[1] == 2304 and gu.pos.is_contiguous()))
        and dn.n == 1152 and dn.block_in == 128 and dn.m == 2304 and dn.block_out == 256
        and dn.pis is None and dn.pass_scale is None
        and (dn.pos is None or (dn.pos.dim() == 2 and dn.pos.shape[1] == 2304 and dn.pos.is_contiguous()))
    )


def can_fuse_itq_combine(dn, k: int, out_dtype) -> bool:
    return (
        isinstance(dn, ITQExpertStage) and bool(dn.present)
        and (not dn.nv_experts or getattr(dn.nv_stage, "_gguf_moe_cuda", False))
        and 1 <= k <= 8 and out_dtype == torch.float32
        and dn.m == 2304 and dn.block_out == 256 and dn.pass_scale is None
        and (dn.pos is None or (dn.pos.dim() == 2 and dn.pos.shape[1] == 2304 and dn.pos.is_contiguous()))
    )


def _default_prefill_chunk_t(dev: torch.device, T: int) -> int:
    env = os.getenv("KAILLM_ITQ_PREFILL_CHUNK_T")
    if env is not None:
        return int(env)
    # On <= 12 GiB GPUs (e.g. RTX 3080), slice T into 1024-token expert-chunked chunks so peak MoE
    # workspace + activations stay < 165 MiB (never decoding all 128 experts at once).
    total_mem = blackwell.total_memory_bytes(dev) or torch.cuda.get_device_properties(dev).total_memory
    if total_mem <= 12 * (1024 ** 3):
        return 1024
    if blackwell.is_gb10(dev) or total_mem < 24 * (1024 ** 3):
        return 4096
    return 2048 if T > 4096 else 4096


def run_fused_itq_pair(gu: ITQExpertStage, dn: ITQExpertStage, x, ids, weights, beta: float, lb: float):
    """Full fused ITQ (v1 or v2 hybrid ITQ+NVFP4) gate_up -> (post+pos+SITU+prep) -> down -> (post+pos+combine)."""
    dev = x.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib = _lib(dev)
    T, k = ids.shape
    R = T * k
    total_mem = blackwell.total_memory_bytes(dev) or torch.cuda.get_device_properties(dev).total_memory
    if R > DECODE_ROWS and total_mem <= 12 * (1024 ** 3):
        sub_t = _default_prefill_chunk_t(dev, T)
        if T > sub_t:
            out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
            for t0 in range(0, T, sub_t):
                t1 = min(t0 + sub_t, T)
                out[t0:t1] = run_fused_itq_pair(gu, dn, x[t0:t1], ids[t0:t1], weights[t0:t1], beta, lb)
            return out
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    w32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.float().contiguous()
    pos_gu_ptr = None if gu.pos is None else gu.pos.data_ptr()
    pos_dn_ptr = None if dn.pos is None else dn.pos.data_ptr()
    gu_hyb = bool(gu.nv_experts)
    dn_hyb = bool(dn.nv_experts)
    any_hyb = gu_hyb or dn_hyb
    use_hyb_ep = any_hyb or k != 8 or blackwell.trust_me_bro_level() >= 2
    use_hyb_comb = dn_hyb or k != 8 or blackwell.trust_me_bro_level() >= 2
    flib = None
    if use_hyb_ep or use_hyb_comb:
        from . import itq_moe_fast
        flib = itq_moe_fast.library(dev)
    gu_nv_ptr = gu.nv_is_u8.data_ptr() if gu_hyb else None
    dn_nv_ptr = dn.nv_is_u8.data_ptr() if dn_hyb else None

    if R <= DECODE_ROWS:
        hyb_stream = ONE_LAUNCH and (gu_hyb or dn_hyb) and _use_hybrid_stream(dev)
        if gu_hyb and hyb_stream:
            from .iq_cuda import run_nvfp4_moe_lut
            y_gu = torch.empty(R, gu.m, dtype=torch.float32, device=dev)
            nv_in_dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            xin_nv = x if (x.dtype == nv_in_dt and x.is_contiguous()) else x.to(nv_in_dt).contiguous()
            main_s = torch.cuda.current_stream(dev)
            side_s = _get_hybrid_stream(dev)
            side_s.wait_stream(main_s)
            with torch.cuda.stream(side_s):
                xin_nv.record_stream(side_s)
                ids32.record_stream(side_s)
                y_gu.record_stream(side_s)
                run_nvfp4_moe_lut(xin_nv, gu.nv_stage.data, ids32, gu.nv_slot, gu.nv_stage.rows, gu.nv_stage.cols, True, k, y_gu)
            gu.run_raw_decode(x, ids, True, out=y_gu, ids32=ids32)
            main_s.wait_stream(side_s)
        else:
            y_gu = gu.run_raw_decode(x, ids, True, ids32=ids32)
            if gu_hyb:
                from .iq_cuda import run_nvfp4_moe_lut
                run_nvfp4_moe_lut(x, gu.nv_stage.data, ids32, gu.nv_slot, gu.nv_stage.rows, gu.nv_stage.cols, True, k, y_gu)
        xq_dn = torch.empty(R * dn.n // 4, dtype=torch.int32, device=dev)
        xs_dn = torch.empty(R * dn.n // 32, dtype=torch.float32, device=dev)
        nv_dt = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        x_dn_nv = torch.empty((R, dn.n), dtype=nv_dt, device=dev) if dn_hyb else None
        if use_hyb_ep:
            dec_mode = 4 if (dn_hyb and nv_dt == torch.float16) else 0
            _check(flib.itq_moe_hybrid_post_situ_prep(
                y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, gu.wscale.data_ptr(), gu_nv_ptr,
                ids32.data_ptr(), dn.su.data_ptr(), dn_nv_ptr,
                xq_dn.data_ptr(), xs_dn.data_ptr(), x_dn_nv.data_ptr() if dn_hyb else None,
                float(beta), float(lb), R, dec_mode, stream,
            ), "hybrid_post_situ_prep_dec")
        else:
            _check(lib.itq_moe_post_situ_prep(
                y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(), dn.su.data_ptr(),
                xq_dn.data_ptr(), xs_dn.data_ptr(), float(beta), float(lb), R, 0, stream,
            ), "post_situ_prep_dec")
        del y_gu
        if dn_hyb and hyb_stream:
            from .iq_cuda import run_nvfp4_moe_lut
            y_dn = torch.empty(R, dn.m, dtype=torch.float32, device=dev)
            main_s = torch.cuda.current_stream(dev)
            side_s = _get_hybrid_stream(dev)
            side_s.wait_stream(main_s)
            with torch.cuda.stream(side_s):
                x_dn_nv.record_stream(side_s)
                ids32.record_stream(side_s)
                y_dn.record_stream(side_s)
                run_nvfp4_moe_lut(x_dn_nv, dn.nv_stage.data, ids32, dn.nv_slot, dn.nv_stage.rows, dn.nv_stage.cols, False, k, y_dn)
            dn._run_decode_gemv(xq_dn, xs_dn, R, ids32, R, 1, dev, stream, out=y_dn)
            main_s.wait_stream(side_s)
            del xq_dn, xs_dn, x_dn_nv
        else:
            y_dn = dn._run_decode_gemv(xq_dn, xs_dn, R, ids32, R, 1, dev, stream)
            del xq_dn, xs_dn
            if dn_hyb:
                from .iq_cuda import run_nvfp4_moe_lut
                run_nvfp4_moe_lut(x_dn_nv, dn.nv_stage.data, ids32, dn.nv_slot, dn.nv_stage.rows, dn.nv_stage.cols, False, k, y_dn)
                del x_dn_nv
    else:
        mode = _default_prefill_mode(dev)
        chunk_t = _default_prefill_chunk_t(dev, T)
        ids_gu_itq = _lut_neg_safe(gu.itq_id_lut, ids) if gu_hyb else ids
        ids_dn_itq = _lut_neg_safe(dn.itq_id_lut, ids) if dn_hyb else ids
        gu_nv_slots = _lut_neg_safe(gu.nv_slot, ids) if gu_hyb else None
        dn_nv_slots = _lut_neg_safe(dn.nv_slot, ids) if dn_hyb else None
        allow_full_decode = total_mem >= 24 * (1024 ** 3)
        if allow_full_decode and mode == "int8_128" and T > chunk_t and gu.block_in in (128, 256) and gu.n % 128 == 0:
            # Decode w8_gu once for all T tokens; sub-chunk FP32 GEMM outputs to cap peak VRAM.
            xin, pis_ptr = gu._prepared_input(x, ids, True)
            xin, x_code = _itq_x_dtype(xin)
            xq_gu = torch.empty((T, gu.n), dtype=torch.int8, device=dev)
            xs_gu = torch.empty((T, gu.n // 128), dtype=torch.float32, device=dev)
            _check(lib.itq_prep_blk128_i8(xin.data_ptr(), x_code, pis_ptr, gu.su.data_ptr(),
                                          xq_gu.data_ptr(), xs_gu.data_ptr(), T, gu.n,
                                          xin.stride(0), gu.block_in, stream), "prep_blk128_i8_chunk")
            w8_gu = gu._decode_all_i8(dev, stream)
            xq_dn = torch.empty((R, dn.n), dtype=torch.int8, device=dev)
            xs_dn = torch.empty((R, dn.n // 128), dtype=torch.float32, device=dev)
            x_dn_nv = torch.empty((R, dn.n), dtype=torch.bfloat16, device=dev) if dn_hyb else None
            for t0 in range(0, T, chunk_t):
                t1 = min(t0 + chunk_t, T)
                r0, r1 = t0 * k, t1 * k
                y_sub = gu._prefill_gemm(xq_gu[t0:t1], xs_gu[t0:t1], ids_gu_itq[t0:t1], True, "int8_128", w8=w8_gu)
                if gu_hyb:
                    gu.nv_stage.run(x[t0:t1], gu_nv_slots[t0:t1], True, out=y_sub)
                if use_hyb_ep:
                    _check(flib.itq_moe_hybrid_post_situ_prep(
                        y_sub.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, gu.wscale.data_ptr(), gu_nv_ptr,
                        ids32[r0:r1].data_ptr(), dn.su.data_ptr(), dn_nv_ptr,
                        xq_dn[r0:r1].data_ptr(), xs_dn[r0:r1].data_ptr(),
                        x_dn_nv[r0:r1].data_ptr() if dn_hyb else None,
                        float(beta), float(lb), r1 - r0, 1, stream,
                    ), "hybrid_post_situ_prep_pf_i8_chunk")
                else:
                    _check(lib.itq_moe_post_situ_prep(
                        y_sub.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32[r0:r1].data_ptr(), dn.su.data_ptr(),
                        xq_dn[r0:r1].data_ptr(), xs_dn[r0:r1].data_ptr(), float(beta), float(lb), r1 - r0, 1, stream,
                    ), "post_situ_prep_pf_i8_chunk")
                del y_sub
            del xq_gu, xs_gu, w8_gu
            # Decode w8_dn once for all T tokens; sub-chunk FP32 GEMM outputs + fused combine.
            w8_dn = dn._decode_all_i8(dev, stream)
            out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
            for t0 in range(0, T, chunk_t):
                t1 = min(t0 + chunk_t, T)
                r0, r1 = t0 * k, t1 * k
                y_sub = dn._prefill_gemm(xq_dn[r0:r1], xs_dn[r0:r1], ids_dn_itq[t0:t1], False, "int8_128", w8=w8_dn)
                if dn_hyb:
                    dn.nv_stage.run(x_dn_nv[r0:r1], dn_nv_slots[t0:t1], False, out=y_sub)
                if use_hyb_comb:
                    _check(flib.itq_moe_hybrid_post_combine(
                        y_sub.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, dn.wscale.data_ptr(), dn_nv_ptr,
                        ids32[r0:r1].data_ptr(), w32[t0:t1].data_ptr(), out[t0:t1].data_ptr(), t1 - t0, k, stream,
                    ), "hybrid_post_combine_chunk")
                else:
                    _check(lib.itq_moe_post_combine(
                        y_sub.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, ids32[r0:r1].data_ptr(),
                        w32[t0:t1].data_ptr(), out[t0:t1].data_ptr(), t1 - t0, stream,
                    ), "post_combine_chunk")
                del y_sub
            del xq_dn, xs_dn, w8_dn
            if x_dn_nv is not None:
                del x_dn_nv
            return out
        y_gu = gu.run_raw_prefill(x, ids_gu_itq, True, mode)
        if gu_hyb:
            gu.nv_stage.run(x, gu_nv_slots, True, out=y_gu)
        nv_pf_dt = torch.float16 if mode == "fp16" else torch.bfloat16
        x_dn_nv = torch.empty((R, dn.n), dtype=nv_pf_dt, device=dev) if dn_hyb else None
        if mode == "int8_128":
            xq_dn = torch.empty((R, dn.n), dtype=torch.int8, device=dev)
            xs_dn = torch.empty((R, dn.n // 128), dtype=torch.float32, device=dev)
            if use_hyb_ep:
                _check(flib.itq_moe_hybrid_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, gu.wscale.data_ptr(), gu_nv_ptr,
                    ids32.data_ptr(), dn.su.data_ptr(), dn_nv_ptr,
                    xq_dn.data_ptr(), xs_dn.data_ptr(), x_dn_nv.data_ptr() if dn_hyb else None,
                    float(beta), float(lb), R, 1, stream,
                ), "hybrid_post_situ_prep_pf_i8")
            else:
                _check(lib.itq_moe_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(), dn.su.data_ptr(),
                    xq_dn.data_ptr(), xs_dn.data_ptr(), float(beta), float(lb), R, 1, stream,
                ), "post_situ_prep_pf_i8")
            del y_gu
            y_dn = dn._prefill_gemm(xq_dn, xs_dn, ids_dn_itq, False, "int8_128")
            del xq_dn, xs_dn
        elif mode == "fp16":
            xr_dn = torch.empty((R, dn.n), dtype=torch.float16, device=dev)
            if use_hyb_ep:
                _check(flib.itq_moe_hybrid_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, gu.wscale.data_ptr(), gu_nv_ptr,
                    ids32.data_ptr(), dn.su.data_ptr(), dn_nv_ptr,
                    xr_dn.data_ptr(), None, x_dn_nv.data_ptr() if dn_hyb else None,
                    float(beta), float(lb), R, 3, stream,
                ), "hybrid_post_situ_prep_pf_f16")
            else:
                _check(lib.itq_moe_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(), dn.su.data_ptr(),
                    xr_dn.data_ptr(), None, float(beta), float(lb), R, 3, stream,
                ), "post_situ_prep_pf_f16")
            del y_gu
            y_dn = dn._prefill_gemm(xr_dn, None, ids_dn_itq, False, "fp16")
            del xr_dn
        else:
            xr_dn = torch.empty((R, dn.n), dtype=torch.bfloat16, device=dev)
            if use_hyb_ep:
                _check(flib.itq_moe_hybrid_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, gu.wscale.data_ptr(), gu_nv_ptr,
                    ids32.data_ptr(), dn.su.data_ptr(), dn_nv_ptr,
                    xr_dn.data_ptr(), None, x_dn_nv.data_ptr() if dn_hyb else None,
                    float(beta), float(lb), R, 2, stream,
                ), "hybrid_post_situ_prep_pf_bf16")
            else:
                _check(lib.itq_moe_post_situ_prep(
                    y_gu.data_ptr(), gu.sv.data_ptr(), pos_gu_ptr, ids32.data_ptr(), dn.su.data_ptr(),
                    xr_dn.data_ptr(), None, float(beta), float(lb), R, 2, stream,
                ), "post_situ_prep_pf_bf16")
            del y_gu
            y_dn = dn._prefill_gemm(xr_dn, None, ids_dn_itq, False, "bf16")
            del xr_dn
        if dn_hyb:
            dn.nv_stage.run(x_dn_nv, dn_nv_slots, False, out=y_dn)
            del x_dn_nv

    out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
    if use_hyb_comb:
        _check(flib.itq_moe_hybrid_post_combine(
            y_dn.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, dn.wscale.data_ptr(), dn_nv_ptr,
            ids32.data_ptr(), w32.data_ptr(), out.data_ptr(), T, k, stream,
        ), "hybrid_post_combine")
    else:
        _check(lib.itq_moe_post_combine(
            y_dn.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, ids32.data_ptr(), w32.data_ptr(),
            out.data_ptr(), T, stream,
        ), "post_combine")
    return out


def run_fused_itq_down_combine(dn: ITQExpertStage, h, ids, weights):
    """Fused ITQ (v1 or v2 hybrid) down -> (post+pos+combine) for layers whose gate_up is non-ITQ."""
    dev = h.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib = _lib(dev)
    T, k = ids.shape
    R = T * k
    ids32 = ids.reshape(-1).to(torch.int32).contiguous()
    w32 = weights if (weights.dtype == torch.float32 and weights.is_contiguous()) else weights.float().contiguous()
    pos_dn_ptr = None if dn.pos is None else dn.pos.data_ptr()
    dn_hyb = bool(dn.nv_experts)
    use_hyb_comb = dn_hyb or k != 8 or blackwell.trust_me_bro_level() >= 2
    flib = None
    if use_hyb_comb:
        from . import itq_moe_fast
        flib = itq_moe_fast.library(dev)
    dn_nv_ptr = dn.nv_is_u8.data_ptr() if dn_hyb else None
    chunk_t = _default_prefill_chunk_t(dev, T)
    mode = _default_prefill_mode(dev)
    ids_dn_itq = _lut_neg_safe(dn.itq_id_lut, ids) if dn_hyb else ids
    dn_nv_slots = _lut_neg_safe(dn.nv_slot, ids) if dn_hyb else None
    total_mem = blackwell.total_memory_bytes(dev) or torch.cuda.get_device_properties(dev).total_memory
    if total_mem >= 24 * (1024 ** 3) and R > DECODE_ROWS and T > chunk_t and mode == "int8_128" and dn.block_in in (128, 256) and dn.n % 128 == 0:
        w8_dn = dn._decode_all_i8(dev, stream)
        out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
        for t0 in range(0, T, chunk_t):
            t1 = min(t0 + chunk_t, T)
            r0, r1 = t0 * k, t1 * k
            rsub = r1 - r0
            hin, pis_ptr = dn._prepared_input(h[r0:r1], ids[t0:t1], False)
            hin, h_code = _itq_x_dtype(hin)
            xq = torch.empty((rsub, dn.n), dtype=torch.int8, device=dev)
            xs = torch.empty((rsub, dn.n // 128), dtype=torch.float32, device=dev)
            _check(lib.itq_prep_blk128_i8(hin.data_ptr(), h_code, pis_ptr, dn.su.data_ptr(),
                                          xq.data_ptr(), xs.data_ptr(), rsub, dn.n,
                                          hin.stride(0), dn.block_in, stream), "prep_blk128_i8_hyb")
            y_sub = dn._prefill_gemm(xq, xs, ids_dn_itq[t0:t1], False, "int8_128", w8=w8_dn)
            if dn_hyb:
                dn.nv_stage.run(h[r0:r1], dn_nv_slots[t0:t1], False, out=y_sub)
            if use_hyb_comb:
                _check(flib.itq_moe_hybrid_post_combine(
                    y_sub.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, dn.wscale.data_ptr(), dn_nv_ptr,
                    ids32[r0:r1].data_ptr(), w32[t0:t1].data_ptr(), out[t0:t1].data_ptr(), t1 - t0, k, stream,
                ), "hybrid_post_combine_chunk")
            else:
                _check(lib.itq_moe_post_combine(
                    y_sub.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, ids32[r0:r1].data_ptr(),
                    w32[t0:t1].data_ptr(), out[t0:t1].data_ptr(), t1 - t0, stream,
                ), "post_combine_hybrid_chunk")
            del xq, xs, y_sub
        del w8_dn
        return out
    y_dn = dn.run_raw_decode(h, ids, False) if R <= DECODE_ROWS else dn.run_raw_prefill(h, ids_dn_itq, False)
    if dn_hyb:
        dn.nv_stage.run(h, dn_nv_slots, False, out=y_dn)
    out = torch.empty((T, dn.m), dtype=torch.float32, device=dev)
    if use_hyb_comb:
        _check(flib.itq_moe_hybrid_post_combine(
            y_dn.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, dn.wscale.data_ptr(), dn_nv_ptr,
            ids32.data_ptr(), w32.data_ptr(), out.data_ptr(), T, k, stream,
        ), "hybrid_post_combine")
    else:
        _check(lib.itq_moe_post_combine(
            y_dn.data_ptr(), dn.sv.data_ptr(), pos_dn_ptr, ids32.data_ptr(), w32.data_ptr(),
            out.data_ptr(), T, stream,
        ), "post_combine_hybrid")
    return out


class SplitGateUp:
    """Split gate / up itq-moe tensors run as one gate_up stage (rows [0, F) gate, [F, 2F) up)."""

    def __init__(self, gate: ITQExpertStage, up: ITQExpertStage):
        if gate.n != up.n or gate.E != up.E:
            raise ValueError("split gate / up itq-moe tensors must share E and n")
        if (not gate.per_expert_su and not up.per_expert_su
                and not torch.equal(gate.su.cpu(), up.su.cpu())):
            raise ValueError("split gate / up itq-moe tensors must share E, n and su")
        self.gate, self.up = gate, up
        self.n = gate.n
        self.E = gate.E
        self.rows = gate.m + up.m

    def run(self, x, ids, shared, pass_index=None):
        return torch.cat([self.gate.run(x, ids, shared, pass_index), self.up.run(x, ids, shared, pass_index)], dim=1)
