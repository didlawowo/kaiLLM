# SPDX-License-Identifier: Apache-2.0
"""GPU parity check of the sm_86 fused QSA prepare (``KAILLM_QWEN4_QSA_PREPARE_CUDA=auto``).

Run on a free RTX 3090 inside the kaiLLM image (needs vLLM's ``qwen4_exp`` and Triton), never
on the card that serves production:

    CUDA_VISIBLE_DEVICES=<free sm_86 card> PYTHONPATH=runtime-source python tests/gpu/check_qwen4_sm86_kernel.py

Checks, on small synthetic shapes (both Q tilings: <= 4096 and > 4096 tokens):

1. the kernel's E4M3 encoder gives PyTorch's saturating FP8 cast on every BF16 value and on
   rounding ties (bit for bit);
2. the sm_86 kernel on a ``uint8`` cache against the release kernel on a BF16 cache: indexer
   Q, compressed cache, raw-state ring, main Q and gate bit for bit; main cache bytes equal to
   ``fp8(bf16 / scale)``. With a scale of 1 they must be identical; with other scales a byte
   may differ by one code where Triton's division rounds differently, at most 1e-4 of them;
3. the fallback (release kernel on a BF16 scratch cache + PyTorch FP8 write) gives the same
   bytes as 2 at scale 1.

Exit code 0 when everything passes, 1 otherwise. Reads no model weights.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "runtime-source"), str(ROOT / "runtime-source" / "gguf-reader")):
    if p not in sys.path:
        sys.path.insert(0, p)

from vllm_gguf_plugin.qwen4 import qsa_prepare_sm86 as sm86  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}{(': ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def build_problem(num_tokens: int, device: torch.device, seed: int) -> dict:
    """One request at positions 0..T-1, indexer D=128 x 4 heads, main D=256, 4 Q / 2 KV heads."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    D, HQ, ratio, state_size, comp_page = 128, 4, 4, 8, 16
    MD, MHQ, MHK, page = 256, 4, 2, 16

    def randn(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).to(device)

    t = num_tokens
    positions = torch.arange(t, dtype=torch.int64, device=device)
    inv = 1.0 / (10000 ** (torch.arange(0, D // 4, dtype=torch.float32) / (D // 4)))
    ang = torch.arange(t + 8, dtype=torch.float32)[:, None] * inv[None, :]
    cos_sin = torch.cat([ang.cos(), ang.sin()], -1).to(device).contiguous()
    groups = t // ratio
    comp_blocks = max(1, -(-max(groups, 1) // comp_page))
    compressed_slots = torch.full((t,), -1, dtype=torch.int64)
    for tok in range(t):
        if (tok + 1) % ratio == 0:
            compressed_slots[tok] = tok // ratio
    work = torch.tensor([[0, i] for i in range(max(groups, 1))], dtype=torch.int32)
    main_blocks = -(-t // page) + 1
    main_slots = torch.arange(t, dtype=torch.int64)
    main_slots[1::7] = -1  # padded tokens are skipped
    return dict(
        args=(
            randn(t, HQ * D),
            randn(t, D),
            positions,
            cos_sin,
            randn(D, scale=0.1),
            randn(D, scale=0.1),
            1e-6,
        ),
        q_out_shape=(t, HQ, D),
        state_shape=(1, state_size, D),
        state_slots=(torch.arange(t, dtype=torch.int64) % state_size).to(device),
        state_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, t], dtype=torch.int32, device=device),
        logical_positions=positions.clone(),
        comp_shape=(comp_blocks, comp_page, D),
        compressed_slots=compressed_slots.to(device),
        work=work.to(device),
        ratio=ratio,
        main_qkv=randn(t, 2 * (MHQ + MHK) * MD, scale=8.0),
        main_q_w=randn(MD, scale=0.1),
        main_k_w=randn(MD, scale=0.1),
        main_cache_base_shape=(main_blocks, MHK, page, 2 * MD),
        main_slots=main_slots.to(device),
    )


def run(launcher, prob: dict, cache_dtype: torch.dtype, k_scale: float, v_scale: float) -> dict:
    device = prob["main_qkv"].device
    q_out = torch.zeros(prob["q_out_shape"], dtype=torch.bfloat16, device=device)
    state = torch.zeros(prob["state_shape"], dtype=torch.bfloat16, device=device)
    comp = torch.zeros(prob["comp_shape"], dtype=torch.bfloat16, device=device)
    base = torch.zeros(prob["main_cache_base_shape"], dtype=cache_dtype, device=device)
    main_cache = base.transpose(1, 2)
    if cache_dtype == torch.uint8:
        main_cache = main_cache.view(torch.float8_e4m3fn)
    main_q, main_gate = launcher(
        *prob["args"],
        q_out,
        state,
        prob["state_slots"],
        prob["state_table"],
        prob["query_start_loc"],
        prob["logical_positions"],
        comp,
        prob["compressed_slots"],
        prob["work"],
        compress_ratio=prob["ratio"],
        mrope_section=None,
        rope_pos_offset=None,
        main_qkv=prob["main_qkv"],
        main_q_norm_weight=prob["main_q_w"],
        main_k_norm_weight=prob["main_k_w"],
        main_eps=1e-6,
        main_kv_cache=main_cache,
        main_slot_mapping=prob["main_slots"],
        main_k_scale=k_scale,
        main_v_scale=v_scale,
    )
    torch.cuda.synchronize()
    return dict(q_out=q_out, state=state, comp=comp, base=base, main_q=main_q, main_gate=main_gate)


def expected_bytes(ref_base: torch.Tensor, k_scale: float, v_scale: float) -> torch.Tensor:
    d = ref_base.shape[-1] // 2
    v = ref_base.float()
    return sm86.torch_e4m3_bytes(torch.cat([v[..., :d] / k_scale, v[..., d:] / v_scale], -1))


def main() -> int:
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    device = torch.device("cuda", torch.cuda.current_device())
    cap = tuple(torch.cuda.get_device_capability(device))
    print(f"device {torch.cuda.get_device_name(device)} capability {cap}")
    if cap != sm86.SM86:
        print("warning: not an sm_86 device, the route would stay off here")

    from vllm.models.qwen4_exp.nvidia.ops.qsa_prepare import qsa_prepare as release
    from vllm_gguf_plugin.qwen4.qsa_prepare_sm86_kernel import encode_e4m3, qsa_prepare_sm86

    x = sm86.selftest_inputs(device)
    ok, bad = sm86.bytes_match(encode_e4m3(x), x)
    check("encoder vs torch FP8 cast", ok, f"{bad} of {x.numel()} differ")

    def sm86_launcher(*a, **kw):
        return qsa_prepare_sm86(*a, **{**kw, "main_kv_cache": kw["main_kv_cache"].view(torch.uint8)})

    def scratch_launcher(*a, **kw):
        return sm86.prepare_on_bf16_scratch(release, a, kw)

    for num_tokens in (5, 64, 4100):
        prob = build_problem(num_tokens, device, seed=num_tokens)
        for k_scale, v_scale in ((1.0, 1.0), (0.37, 1.9)):
            tag = f"T={num_tokens} scales={k_scale}/{v_scale}"
            ref = run(release, prob, torch.bfloat16, 1.0, 1.0)
            got = run(sm86_launcher, prob, torch.uint8, k_scale, v_scale)
            for key in ("q_out", "state", "comp", "main_q", "main_gate"):
                check(f"{tag} {key} identical", torch.equal(ref[key], got[key]))
            want = expected_bytes(ref["base"], k_scale, v_scale)
            diff = got["base"] != want
            n_diff = int(diff.sum())
            if k_scale == 1.0 and v_scale == 1.0:
                check(f"{tag} main cache bytes", n_diff == 0, f"{n_diff} differ")
            else:
                step = (got["base"].int() - want.int()).abs()
                frac = n_diff / want.numel()
                check(
                    f"{tag} main cache bytes",
                    int(step.max()) <= 1 and frac <= 1e-4,
                    f"{n_diff} differ ({frac:.2e}), max step {int(step.max())}",
                )
            fb =run(scratch_launcher, prob, torch.uint8, k_scale, v_scale)
            fb_diff = int((fb["base"] != want).sum())
            check(f"{tag} fallback bytes", fb_diff == 0, f"{fb_diff} differ")
            for key in ("main_q", "main_gate", "q_out"):
                check(f"{tag} fallback {key} identical", torch.equal(ref[key], fb[key]))

    print("PASS" if not FAILURES else f"FAIL ({len(FAILURES)}): {', '.join(FAILURES)}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
