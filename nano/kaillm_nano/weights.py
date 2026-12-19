"""GGUF checkpoint access. Materialize only a bounded group of routed experts."""
import re
import numpy as np
from .formats import ggml_mxfp4_to_ocp, logical_tensor, q8_0, unpack


def read(paths):
    import gguf
    layers = {}
    root = {}
    fields = {}
    for path in paths:
        reader = gguf.GGUFReader(str(path), mode="r")
        fields.update({k:v.contents() for k,v in reader.fields.items()
                       if k.startswith("nemochonk.") or k=="general.architecture"})
        for tensor in reader.tensors:
            name = tensor.name.removesuffix(".weight")
            match = re.fullmatch(r"blk\.(\d+)\.(.+)",name)
            dest = root
            if match:
                dest = layers.setdefault(int(match[1]),{})
                name = match[2]
            if name in dest:
                raise ValueError(f"duplicate GGUF tensor {tensor.name}")
            dest[name] = logical_tensor(tensor)
    return fields,root,layers


def array(tensor):
    kind = tensor.tensor_type.name
    if kind == "Q8_0":
        return q8_0(tensor.data.view(np.uint8))
    if kind=="MXFP4":
        # Ordinary projections only. Routed experts never enter dense().
        packed,scales = ggml_mxfp4_to_ocp(tensor.data.view(np.uint8))
        return unpack(np.concatenate((packed,scales),axis=-1))
    if kind=="BF16":
        # GGUF BF16 may be exposed as raw bytes. Preserve the FP32 high bits.
        raw = tensor.data.view("<u2").reshape(tuple(map(int,tensor.shape[::-1])))
        return (raw.astype("<u4") << 16).view("<f4")
    if kind in ("F32","F16"):
        return tensor.data
    raise ValueError(f"unsupported {tensor.name}: {kind}")


def dense(tensor,device):
    import torch
    # Chunk the vocabulary matrices to bound peak host allocations.
    dtype = torch.bfloat16 if tensor.tensor_type.name in ("Q8_0","MXFP4") else torch.float32
    shape = tuple(int(i) for i in tensor.shape[::-1])
    if len(shape)==2 and shape[0] > 16384 and tensor.tensor_type.name=="Q8_0":
        out = torch.empty(shape,device=device,dtype=dtype)
        for start in range(0,shape[0],2048):
            part = q8_0(tensor.data[start:start+2048].view(np.uint8))
            out[start:start+len(part)].copy_(torch.from_numpy(part))
        return out
    return torch.as_tensor(np.array(array(tensor),copy=True),dtype=dtype,device=device)


def expert_batches(pair,device,chunk=8):
    import torch
    for start in range(0,512,chunk):
        ids = list(range(start,min(512,start+chunk)))
        packed,scales = [],[]
        for name,rows,cols in (("ffn_up_exps",4096,768),("ffn_down_exps",768,4096)):
            t = pair[name]
            if t.tensor_type.name!="MXFP4" or tuple(t.shape)!=(cols,rows,512):
                raise ValueError(f"unexpected expert layout for {t.name}")
            src = t.data.view(np.uint8).reshape(512,rows,-1)[start:start+len(ids)]
            data,scale = ggml_mxfp4_to_ocp(src)
            packed.append(torch.from_numpy(data).to(device))
            scales.append(torch.from_numpy(scale).to(device))
        yield ids, (*packed,*scales)


def layout(layers):
    if sorted(layers)!=list(range(40)):
        raise ValueError("need both GGUF shards and 40 trunk blocks")
    expert = [i for i in range(40) if "ffn_up_exps" in layers[i]]
    if len(expert)!=28 or sum("ssm_a" in x for x in layers.values())!=32:
        raise ValueError("expected 28 MoE and 32 GDP blocks")
    cut = expert[14]
    return [int(i>=cut) for i in range(40)]


def placement(free, reserve, layers, cap):
    # 2 matrices per expert, 17 bytes per group of 32 values.
    size = 2*768*4096//32*17
    if free < reserve:
        raise MemoryError("insufficient free VRAM before allocating routed experts")
    hot = min(cap,(free-reserve)//(layers*size))
    return hot,(512-hot)*size*layers


def load_matrix(tensor,device,mode):
    if mode=="q8_0" and tensor.tensor_type.name=="Q8_0" and len(tensor.shape)==2:
        import torch
        from .q8 import Q8
        k,n = map(int,tensor.shape)
        if k%32 or tensor.data.nbytes!=n*(k//32)*34:
            raise ValueError(f"invalid Q8_0 geometry in {tensor.name}")
        raw = tensor.data.view(np.int8).reshape(n,k//32,34)
        # Copy to the device once, without expanding the checkpoint on the host.
        return Q8(torch.from_numpy(raw).to(device).contiguous())
    return dense(tensor,device)
