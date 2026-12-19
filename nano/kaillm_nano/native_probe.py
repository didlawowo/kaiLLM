"""CPU-only vLLM 9192bb29 interface probe. Run in its own Python process.

No model, scheduler, CUDA kernels or weight loading. The KV registration
exists only in this process. Expected SM86 restrictions are diagnostic data.
"""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace


def pp_caps():
    from vllm.v1.core.sched.pp_utils import PPMicrobatchCap

    # One synthetic waiting request, 1537 uncached tokens, two stages.
    # Model the alignment flags supplied by Scheduler, not actual prefix hits.
    sched = SimpleNamespace(
        scheduler_config=SimpleNamespace(pp_microbatch_min_tokens=512,
            enable_chunked_prefill=True, disable_chunked_mm_input=False),
        waiting=[1537], kv_holding_waiting=[], async_kv_waiting=[],
        running=[], _inflight_prefills=[], num_prefill_lookahead=0,
        prefill_estimator=SimpleNamespace(num_prefill_tokens=int))
    caps = {}
    for label, aligned, stride in (("unaligned", False, 1),
                                  ("hybrid_prefix", True, 1),
                                  ("chunk_alignment_64", False, 64)):
        sched.need_mamba_block_aligned_split = aligned
        sched.prefill_chunk_alignment = stride
        cap = PPMicrobatchCap.create(sched, 2)
        caps[label] = None if cap is None else cap.apply(2048)
    return caps


def kv_registration():
    import torch
    from vllm.config.cache import CacheConfig, is_known_kv_cache_dtype, register_kv_cache_dtype
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.kv_cache_interface import KVQuantMode, get_kv_quant_mode

    key = "kaillm_probe_mxfp4"
    if is_known_kv_cache_dtype(key):
        raise RuntimeError(f"probe dtype already registered: {key}")

    @register_kv_cache_dtype(key)
    class ProbeDtype:
        name = key

        def torch_dtype(self):
            return torch.uint8

        def quant_mode(self):
            return KVQuantMode.CUSTOM

    cfg = CacheConfig(cache_dtype=key, block_size=64)
    return (cfg.cache_dtype == key and STR_DTYPE_TO_TORCH_DTYPE[key] == torch.uint8
            and get_kv_quant_mode(key) == KVQuantMode.CUSTOM)


def sparse_contract(root):
    # Avoid importing the NVIDIA execution stack in a GPU-less build.
    src = root / "models/mistral/mistral5/nvidia/sparse_mqa.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    backend = next(c for c in tree.body if isinstance(c, ast.ClassDef)
                   and c.name == "MistralSparseMQABackend")
    dtypes = next(ast.literal_eval(n.value) for n in backend.body
                  if isinstance(n, ast.AnnAssign)
                  and ast.unparse(n.target) == "supported_kv_cache_dtypes")
    fn = next(n for n in backend.body if isinstance(n, ast.FunctionDef)
              and n.name == "supports_compute_capability")
    test = fn.body[-1].value if isinstance(fn.body[-1], ast.Return) else None
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.In)
            and ast.unparse(test.left) == "capability.major"):
        raise ValueError("review changed sparse MQA capability check")
    return dict(sm86=8 in ast.literal_eval(test.comparators[0]), cache_dtypes=dtypes,
                explicit_backend=any(isinstance(n, ast.keyword) and n.arg == "attn_backend"
                    and ast.unparse(n.value) == backend.name for n in ast.walk(tree)))


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = dict(test="native_cpu_interfaces", ok=False, model_executed=False)
    try:
        import torch
        import vllm
        result["vllm"] = vllm.__version__
        result["sparse_mqa_source"] = sparse_contract(Path(vllm.__file__).parent)
        result["pp_cap_tokens"] = pp_caps()
        result["custom_uint8_kv_registered"] = kv_registration()
        result["torch_cuda_initialized"] = torch.cuda.is_initialized()
        result["ok"] = (result["custom_uint8_kv_registered"]
                        and not result["torch_cuda_initialized"]
                        and result["pp_cap_tokens"] == dict(
                            unaligned=769, hybrid_prefix=None, chunk_alignment_64=None))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
