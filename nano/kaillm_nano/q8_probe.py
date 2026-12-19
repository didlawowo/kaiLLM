"""Accuracy and kernel timings relative to the p2 BF16 path."""
from types import SimpleNamespace
import numpy as np
import torch
import triton
import triton.language as tl
import torch.nn.functional as F

from .formats import q8_0
from .weights import load_matrix


@triton.jit
def _expand(Codes,Scales,Out,Groups,BLOCK:tl.constexpr):
    group = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    lane = tl.arange(0,32)
    scale = tl.load(Scales+group*17,group<Groups,0.).to(tl.float32)
    code = tl.load(Codes+group[:,None]*34+2+lane[None,:],
                   group[:,None]<Groups,0).to(tl.float32)
    tl.store(Out+group[:,None]*32+lane[None,:],code*scale[:,None],group[:,None]<Groups)


def check(args, timed):
    rng = np.random.default_rng(42)
    cases = []
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for n,k in [(73,96), (4096,768), (768,4096), (3072,3072), (9216,3072)]:
        raw = rng.integers(0,256,(n,k//32,34),dtype=np.uint8)
        scales = rng.uniform(-.002,.002,size=(n,k//32,1)).astype("<f2")
        raw[...,:2] = scales.view(np.uint8)
        raw[0,0,:4] = [0,0,128,127]
        tensor = SimpleNamespace(shape=(k,n),data=raw,tensor_type=SimpleNamespace(name="Q8_0"))
        packed = load_matrix(tensor,torch.device("cuda"),"q8_0")
        dense = torch.from_numpy(q8_0(raw.reshape(n,-1))).cuda().bfloat16()
        ids = torch.tensor([[n-1,0],[1,n-1]],device="cuda")
        torch.testing.assert_close(packed[ids],dense[ids],atol=0,rtol=0)
        shapes = [(args.batch,1,k),(args.batch,3,k),(2,k),(4,k),(64,k)]
        if args.test=="q8-prefill":
            shapes = [(args.batch*t,k) for t in (64,128,256,512)]
            expanded = torch.empty_like(dense)
            def expand():
                groups = n*k//32
                _expand[(triton.cdiv(groups,32),)](
                    packed.blocks,packed.blocks.view(torch.float16),expanded,groups,32)
                return expanded
            torch.testing.assert_close(expand(),dense,atol=0,rtol=0)
            expand_ms = timed(expand,args.steps)
        for shape in dict.fromkeys(shapes):
            x = torch.randn(shape,device="cuda",dtype=torch.bfloat16)
            ref = F.linear(x,dense)
            output = packed.linear(x)
            err = float((output.float()-ref.float()).norm()/ref.float().norm())
            if not err < .005:
                raise AssertionError(f"Q8_0 {shape} x {n} relative L2 {err}")
            cases.append(dict(n=n,k=k,m=x.numel()//k,relative_l2=err,
                              saved_bytes=packed.saved,
                              bf16_ms=timed(lambda: F.linear(x,dense),args.steps),
                              kernel="gemv" if x.numel()//k<=4 else "mm",
                              mm_ms=timed(lambda: packed.linear(x,force_mm=True),args.steps),
                              q8_ms=timed(lambda: packed.linear(x),args.steps)))
            if args.test=="q8-prefill":
                cases[-1].update(chunk=shape[0]//args.batch,expand_ms=expand_ms,
                                 temporary_bytes=expanded.numel()*expanded.element_size(),
                                 expand_bf16_ms=timed(lambda:F.linear(x,expand()),args.steps))
    return dict(cases=cases)
