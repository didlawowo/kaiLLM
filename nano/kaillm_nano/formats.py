"""Little-endian GGUF conversions and the Nano MXFP4 cache reference."""
import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
MID = (E2M1[:-1] + E2M1[1:]) / 2


def blocks(raw, size):
    x = np.asarray(raw)
    if x.dtype != np.uint8 or not x.ndim or x.shape[-1] % size:
        raise ValueError(f"expected packed uint8 blocks of {size} bytes")
    return x.reshape(*x.shape[:-1], -1, size)


def ggml_mxfp4_to_ocp(raw):
    """Preserve E8M0 exactly. Input [..., rows, groups * 17]."""
    b = blocks(raw, 17)
    q = b[..., 1:]
    v = np.concatenate((q & 15, q >> 4), axis=-1)
    packed = v[..., ::2] | (v[..., 1::2] << 4)
    return packed.reshape(*b.shape[:-2], -1), b[..., 0].copy()


def q8_0(raw):
    b = blocks(raw, 34)
    scale = b[..., :2].copy().view("<f2").astype(np.float32)
    return (scale * b[..., 2:].view(np.int8)).reshape(*b.shape[:-2], -1)


def pack(x):
    """32 channels per E8M0 scale, round E2M1 ties to even, saturate."""
    x = np.asarray(x, dtype=np.float32)
    if not x.ndim or x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("finite groups of 32 required")
    v = x.reshape(*x.shape[:-1], -1, 32)
    # OCP shared exponent floor(log2(amax)) - 2, zero groups use 1.
    peak = np.max(abs(v), axis=-1, keepdims=True)
    exp = np.where(peak == 0, 0, np.frexp(peak)[1] - 3).clip(-126, 127)
    z = np.ldexp(abs(v), -exp)
    codes = np.searchsorted(MID, z).astype(np.uint8)
    codes += ((codes & 1) & (z == MID[codes.clip(max=6)]).astype(np.uint8))
    codes |= (v < 0).astype(np.uint8) << 3
    q = codes[..., ::2] | (codes[..., 1::2] << 4)
    # Contiguous payload first, then one byte per group.
    return np.concatenate((q.reshape(*x.shape[:-1], -1),
                           (exp[..., 0] + 127).astype(np.uint8)), axis=-1)


def unpack(raw):
    b = blocks(raw, 17)
    groups = b.shape[-2]
    q = np.asarray(raw)[..., :16*groups]
    v = np.stack((q & 15, q >> 4), axis=-1).reshape(*q.shape[:-1], groups, 32)
    e = np.asarray(raw)[..., 16*groups:].astype(np.int32) - 127
    if np.any(e == 128):
        raise ValueError("reserved E8M0 code")
    vals = np.where(v >= 8, -E2M1[v & 7], E2M1[v & 7])
    return np.ldexp(vals, e[..., None]).reshape(*q.shape[:-1], -1)


def expert_shard(raw, projection, rank, tp=2):
    """Slice before conversion. One expert per call, no full checkpoint copy."""
    if not 0 <= rank < tp or projection not in ("w1", "w2"):
        raise ValueError("invalid rank or projection")
    rows, cols = (4096, 768) if projection == "w1" else (768, 4096)
    if raw.shape != (rows, cols // 32 * 17) or 4096 % (32 * tp):
        raise ValueError("unexpected Nano expert geometry")
    width = 4096 // tp
    if projection == "w1":
        return ggml_mxfp4_to_ocp(raw[rank*width:(rank+1)*width])
    width = width // 32 * 17
    return ggml_mxfp4_to_ocp(raw[:, rank*width:(rank+1)*width])


def iter_experts(paths, rank, tp=2):
    """Yield (GGUF block number, expert id, projection, codes, scales)."""
    import gguf
    import re
    seen = set()
    for path in paths:
        reader = gguf.GGUFReader(str(path), mode="r")
        for t in reader.tensors:
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps(?:\.weight)?", t.name)
            if not m:
                continue
            block = int(m[1])
            proj = "w1" if m[2] == "up" else "w2"
            shape = (768, 4096, 512) if proj == "w1" else (4096, 768, 512)
            if (block, proj) in seen or tuple(t.shape) != shape or t.tensor_type.name != "MXFP4":
                raise ValueError(f"invalid or duplicate expert tensor {t.name}")
            seen.add((block, proj))
            for i, raw in enumerate(t.data.view(np.uint8).reshape(512, shape[1], -1)):
                yield block, i, proj, *expert_shard(raw, proj, rank, tp)
    if len(seen) != 56 or len({block for block, _ in seen}) != 28:
        raise ValueError("expected 28 complete MoE layers, supply both GGUF shards")
