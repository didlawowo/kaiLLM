"""Image smoke tests. GPU tests require one visible GPU. The CPU test requires none."""
import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import traceback
import numpy as np
from .formats import pack, unpack


def timed(fn, n):
    for _ in range(3):
        fn()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(n):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n


def attention(args):
    from .kv import write, attend
    from .indexer import select
    n, b = args.context, args.batch
    device = "cuda"
    page = 64
    pages = n // page
    table = torch.randperm(b * pages, device=device, dtype=torch.int32).reshape(b, pages)
    from .paged import views
    from .tiles import splits
    storage = torch.empty((b*pages,page,528),device=device,dtype=torch.uint8)
    cache,keys = views(storage)
    # Stream test data in bounded chunks. Compare each selected row on CPU below.
    for offset in range(0, b*n, 4096):
        slots = torch.arange(offset, min(offset+4096, b*n), device=device)
        data = torch.randn(len(slots), 512, device=device, dtype=torch.bfloat16)
        write(data[:, :256], data[:, 256:], cache, slots)
        if offset == 0:
            ref = pack(data.float().cpu().numpy())
            np.testing.assert_array_equal(cache.view(-1, 272)[:len(slots)].cpu().numpy(), ref)
    before = cache[0, 0].clone()
    zeros = torch.zeros(1, 256, device=device)
    write(zeros, zeros, cache, torch.tensor([-1], device=device))
    torch.testing.assert_close(cache[0, 0], before)
    # Match the target's flattened verification window, including repeated
    # request IDs and distinct causal positions within each conversation.
    width = args.width
    rows = b*width
    slots = torch.arange(b,device=device)
    ends = n-1-slots
    if n==4096 and b>1 and width<=64:
        ends[0] = 63
    req = slots.repeat_interleave(width)
    pos = (ends[:,None]-width+1+torch.arange(width,device=device)).flatten()
    idx = torch.randn(rows,4,128,device=device,dtype=torch.bfloat16)
    keys.normal_()
    weights = torch.randn(rows, 4, device=device)
    def select_ids():
        return select(idx, weights, keys, table, req, pos, n)
    ids = select_ids()
    def grouped_ids():
        return select(idx,weights,keys,table,req,pos,n,query_width=width)
    alt = grouped_ids() if width>=16 else ids
    if width>=16:
        assert not (alt>pos[:,None]).any().item()
        assert torch.equal((alt>=0).sum(1),(pos+1).clamp_max(2048))
    q = torch.randn(rows,16,256,device=device,dtype=torch.bfloat16)
    def decode():
        return attend(q, cache, table, req, ids)
    out = decode()
    def tiled():
        return attend(q,cache,table,req,ids,tiled=True)
    fast = tiled()
    torch.testing.assert_close(fast.float(),out.float(),atol=.002,rtol=.01)
    for r in sorted({i*width+j for i in range(b) for j in (0,width//2,width-1)}):
        slot = r//width
        valid = ids[r][ids[r] >= 0].long()
        length = int(pos[r]) + 1
        assert len(valid) == min(length, 2048) and int(valid.max()) < length
        # Independent dense reference, compare score values to allow exact ties.
        all_keys = keys[table[slot].long()].reshape(n, 128)[:length].float()
        score = (all_keys @ idx[r].float().T).relu() @ weights[r]
        torch.testing.assert_close(score[valid], score.topk(len(valid)).values,
                                   rtol=2e-4, atol=2e-4)
        selected = alt[r][alt[r]>=0].long()
        torch.testing.assert_close(score[selected],score.topk(len(valid)).values,
                                   rtol=2e-4,atol=2e-4)
        raw = cache[table[slot, valid // page].long(), valid % page].cpu().numpy()
        kv = torch.from_numpy(unpack(raw)).cuda()
        ref = (q[r].float() @ kv[:, :256].T / 16).softmax(-1) @ kv[:, 256:]
        torch.testing.assert_close(out[r].float(), ref, atol=.002, rtol=.01)
        torch.testing.assert_close(fast[r].float(),ref,atol=.002,rtol=.01)
    assert not attend(q,cache,table,req,torch.full_like(ids,-1),tiled=True).count_nonzero().item()
    assert not attend(q, cache, table, req, torch.full_like(ids,-1)).count_nonzero().item()
    return dict(cache_bytes=cache.numel(),heads=q.shape[1],query_rows=rows, attention_ms=timed(decode, args.steps),
                row_bytes=cache.stride(1), splits=splits(rows,ids.shape[1]),
                max_abs=float((fast.float()-out.float()).abs().max()),
                index_tiled_ms=timed(grouped_ids,args.steps) if width>=16 else None,
                index_changed_rows=int((ids.sort().values!=alt.sort().values).any(1).sum()),
                tiled_ms=timed(tiled,args.steps),index_ms=timed(select_ids, args.steps))


def marlin(args):
    from .moe import SplitExperts, repack, run
    from .formats import E2M1
    count, width = 16, 2048
    # Nano TP2 geometry with a small local expert pool.
    def weight(m,n):
        return torch.randint(256,(count,m,n//2),device="cuda",dtype=torch.uint8)
    a, b = weight(width,768), weight(768,width)
    sa = torch.full((count,width,24),121,dtype=torch.uint8,device="cuda")
    sb = torch.full((count,768,width//32),121,dtype=torch.uint8,device="cuda")
    x = torch.randn(args.batch,768,dtype=torch.bfloat16,device="cuda")
    ids = ((torch.arange(10,device="cuda")[None,:] +
            torch.arange(args.batch,device="cuda")[:,None]*3 + 4) % count).int()
    weights = torch.rand(ids.shape, device="cuda").softmax(-1) * 3.16
    lut = torch.tensor(np.r_[E2M1,-E2M1],device="cuda")
    def dense(t):
        return lut[torch.stack([t & 15, t >> 4],-1).long()].flatten(1) / 64
    ref = torch.zeros_like(x,dtype=torch.float32)
    for i in range(count):
        r, j = torch.where(ids == i)
        if r.numel():
            z = (x[r].float() @ dense(a[i]).T).bfloat16()
            h = (16 * torch.tanh(z.float()/16)).bfloat16().relu().square()
            ref[r] += (h.float() @ dense(b[i]).T) * weights[r,j,None]
    packed = repack(a,b,sa,sb)
    def local():
        return run(x, packed, weights, ids, count)
    y = local()
    error = float((y.float()-ref).norm()/ref.norm())
    if not error < .03:
        raise AssertionError(f"Marlin relative L2 {error}")
    report = dict(relative_l2=error, local_ms=timed(local,args.steps))
    if args.uva:
        split = SplitExperts(range(10),count,[(list(range(count)),(a,b,sa,sb))],32<<20)
        def mixed():
            return split(x,weights,ids)
        diff = float((mixed().float()-y.float()).norm()/y.float().norm())
        if not diff < .02:
            raise AssertionError(f"UVA relative L2 {diff}")
        report.update(uva_ms=timed(mixed,args.steps), uva_relative_l2=diff,
                      cold_fraction=float((ids>=10).float().mean()))
    return report


def cpu(args):
    env = dict(os.environ,OMP_NUM_THREADS=str(args.threads),OMP_DYNAMIC="false")
    proc = subprocess.run(["kaillm-cold-cpu",str(args.routes),str(args.steps)],
                          env=env,capture_output=True,text=True)
    if proc.returncode:
        raise RuntimeError(f"AVX2/FMA probe failed ({proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("test",choices=["attention","marlin","paged","q8","q8-prefill","cpu"])
    p.add_argument("--context",type=int,choices=[4096,16384,32768,131072],default=4096)
    p.add_argument("--batch",type=int,choices=[1,2,4,6],default=4)
    p.add_argument("--width",type=int,choices=[1,2,3,4,64,512],default=1,help="attention target window")
    p.add_argument("--steps",type=int,choices=range(1,101),default=10)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--routes",type=int,default=53)
    p.add_argument("--uva",action="store_true")
    args = p.parse_args(argv)
    if args.width!=1 and args.test!="attention":
        p.error("--width applies only to attention")
    if not 1<=args.threads<=256 or not 1<=args.routes<=280:
        p.error("threads must be 1..256 and routes 1..280")
    return args


def header(args):
    result = dict(test=args.test,steps=args.steps,ok=False)
    if args.test=="cpu":
        result.update(threads=args.threads,routes=args.routes)
    else:
        result["batch"] = args.batch
        if args.test=="attention":
            result["context"] = args.context
            result["width"] = args.width
        if args.test=="marlin":
            result["uva"] = args.uva
    return result


def main():
    global torch
    args = parse()
    result = header(args)
    result["argv"] = sys.argv[1:]
    try:
        if args.test == "cpu":
            result.update(cpu(args),ok=True)
            print(json.dumps(result),flush=True)
            return 0
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expose exactly one authorized GPU")
        result.update(gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                      torch=torch.__version__,cuda=torch.version.cuda,
                      triton=importlib.metadata.version("triton"))
        if args.test in ("marlin","paged"):
            result["vllm"] = importlib.metadata.version("vllm")
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode():
            if args.test in ("q8","q8-prefill"):
                from .q8_probe import check
                result.update(check(args,timed))
            elif args.test == "paged":
                from .integration import check
                result.update(check(args))
            else:
                result.update((attention if args.test == "attention" else marlin)(args))
        torch.cuda.synchronize()
        result.update(ok=True, peak_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        result["error"] = traceback.format_exc()
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
