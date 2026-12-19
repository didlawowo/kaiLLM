"""CPU-only inventory and validation for the separate Nano MTP GGUF."""
import argparse
import json
from pathlib import Path

from .weights import read

EXPERT = ("ffn_up_exps","ffn_down_exps")
SHAPES = {"ffn_up_exps":(768,4096,512),"ffn_down_exps":(4096,768,512)}
REQUIRED = {
    "nextn.enorm","nextn.hnorm","nextn.eh_proj","nextn.shared_head_norm",
    "attn_norm","attn_q","attn_k","attn_v","attn_output",
    "indexer.q_norm","indexer.q_norm.bias","indexer.k_norm","indexer.k_norm.bias",
    "indexer.attn_q_b","indexer.attn_k","indexer.proj",
    "ffn_norm","ffn_gate_inp","exp_probs_b.bias","ffn_latent_down","ffn_latent_up",
    "ffn_routed_norm","ffn_up_shexp","ffn_down_shexp",*EXPERT,
}


def inventory(tensors):
    return {t.name:dict(type=t.tensor_type.name,
                        ggml_type=int(t.tensor_type.value),
                        shape=list(map(int,t.shape)),bytes=int(t.data.nbytes))
            for t in tensors.values()}


def validate(tensors):
    errors = []
    missing = REQUIRED - tensors.keys()
    if missing:
        errors.append("missing "+", ".join(sorted(missing)))
    kinds = set()
    for key,t in tensors.items():
        kind = t.tensor_type.name
        if key in SHAPES:
            kinds.add(kind)
            cols,rows,count = SHAPES[key]
            block = {"MXFP4":17,"Q8_0":34}.get(kind)
            if (block is None or tuple(t.shape)!=SHAPES[key]
                    or t.data.nbytes!=cols//32*block*rows*count):
                errors.append(f"invalid packed expert {t.name}")
        elif kind not in ("F32","F16","BF16","Q8_0","MXFP4"):
            errors.append(f"unsupported {t.name} type {kind}")
    if len(kinds)>1:
        errors.append("up/down experts must have the same type")
    if errors:
        raise ValueError("MTP: "+"; ".join(errors)+"; received "+json.dumps(inventory(tensors)))
    return kinds.pop()


def load(path):
    _,root,layers = read([path])
    if len(layers)!=1:
        received = {i:inventory(tensors) for i,tensors in layers.items()}
        raise ValueError("expected one MTP layer, received "+json.dumps(received))
    block,tensors = next(iter(layers.items()))
    kind = validate(tensors)
    info = dict(block=block,expert_type=kind,
                backend="marlin_mxfp4" if kind=="MXFP4" else "q8_0",
                expert_file_bytes=sum(int(tensors[k].data.nbytes) for k in EXPERT),
                tensors=inventory(tensors),root=inventory(root))
    return tensors,info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf",type=Path)
    try:
        _,info = load(parser.parse_args().gguf)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(info,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
