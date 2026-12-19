"""Read-only validation of Nano GGUF geometry and a TP2 conversion against Mistral."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .formats import expert_shard, logical_tensor


def inspect(paths, expert=17, block=3, official=None, sublayer=None):
    import gguf
    import re
    if not 0 <= expert < 512 or block < 0:
        raise ValueError("invalid expert or block")
    if official is not None and sublayer is None:
        raise ValueError("provide the official MoE sublayer, not the GGUF block id")
    seen = set()
    hashes = {}
    total = 0
    for path in paths:
        reader = gguf.GGUFReader(str(path), mode="r")
        for t in reader.tensors:
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps(?:\.weight)?", t.name)
            if not m:
                continue
            t = logical_tensor(t)
            layer = int(m[1])
            proj = "w1" if m[2] == "up" else "w2"
            shape = (768,4096,512) if proj == "w1" else (4096,768,512)
            if (layer,proj) in seen or tuple(t.shape) != shape or t.tensor_type.name != "MXFP4":
                raise ValueError(f"unexpected tensor {t.name} {t.shape} {t.tensor_type}")
            seen.add((layer,proj))
            total += t.data.nbytes
            if layer != block:
                continue
            raw = t.data.view(np.uint8).reshape(512,shape[1],-1)[expert]
            parts = [expert_shard(raw,proj,r) for r in range(2)]
            for i,leaf in enumerate(("weight","weight_scale")):
                full = np.concatenate([p[i] for p in parts],axis=0 if proj=="w1" else 1)
                hashes[f"{proj}.{leaf}"] = hashlib.sha256(full.tobytes()).hexdigest()
                if official is not None:
                    name = f"layers.{sublayer}.experts.{expert}.{proj}.{leaf}"
                    np.testing.assert_array_equal(full,read_tensor(official,name,full.shape))
    if len(seen)!=56 or len({b for b,_ in seen})!=28 or len(hashes)!=4:
        raise ValueError("incomplete GGUF or missing selected block")
    if total != 28*512*2*768*4096//32*17:
        raise ValueError("invalid total MXFP4 payload size")
    return dict(block=block,expert=expert,expert_bytes=total,sha256=hashes,
                official_compared=official is not None)


def read_tensor(index_path,name,shape):
    index_path = Path(index_path)
    shard = (index_path.parent / json.loads(index_path.read_text())["weight_map"][name]).resolve()
    if shard.parent != index_path.parent.resolve() or shard.suffix != ".safetensors":
        raise ValueError("expected local safetensors shard")
    with shard.open("rb") as f:
        n = int.from_bytes(f.read(8),"little")
        if not 0 < n <= 100_000_000:
            raise ValueError("invalid safetensors header length")
        entry = json.loads(f.read(n))[name]
        start,end = entry["data_offsets"]
        if (entry["dtype"]!="U8" or tuple(entry["shape"])!=shape
                or start<0 or end-start!=int(np.prod(shape))):
            raise ValueError(f"invalid official tensor {name}")
        f.seek(8+n+start)
        return np.frombuffer(f.read(end-start),dtype=np.uint8).reshape(shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths",nargs="+")
    p.add_argument("--block",type=int,default=3)
    p.add_argument("--expert",type=int,default=17)
    p.add_argument("--official",type=Path)
    p.add_argument("--sublayer",type=int)
    print(json.dumps(inspect(**vars(p.parse_args()))))
