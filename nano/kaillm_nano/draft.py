"""Direct Q8_0 matrix-vector products for the separate MTP routed experts."""
import torch
import triton
import triton.language as tl


@triton.jit
def _q8(X, Codes, Scales, Ids, Y, N: tl.constexpr, K: tl.constexpr,
        UP: tl.constexpr):
    route = tl.program_id(0)
    expert = tl.load(Ids + route).to(tl.int64)
    row = tl.program_id(1)*8 + tl.arange(0,8)
    xrow = route // 10 if UP else route
    acc = tl.zeros((8,128),tl.float32)
    for j in range(K//128):
        d = j*128 + tl.arange(0,128)
        x = tl.load(X + xrow*K + d).to(tl.float32)
        g = (expert*N + row[:,None])*(K//32) + d[None,:]//32
        a = tl.load(Codes + g*34 + 2 + d[None,:]%32).to(tl.float32)
        scale = tl.load(Scales + g*17).to(tl.float32)
        acc += a * scale * x[None,:]
    tl.store(Y + route*N + row,tl.sum(acc,1))


def q8_experts(x,pair,weights,ids):
    ids = ids.contiguous()
    def apply(t,name,n,k,up):
        w = pair[name]
        y = torch.empty(ids.numel(),n,device=t.device,dtype=torch.bfloat16)
        _q8[(ids.numel(),n//8)](t.contiguous(),w,w.view(torch.float16),ids,y,n,k,up)
        return y
    a = apply(x,"ffn_up_exps",4096,768,True)
    h = (16*torch.tanh(a.float()/16)).relu().square().bfloat16()
    b = apply(h,"ffn_down_exps",768,4096,False)
    return (b.view(len(x),10,768).float()*weights[:,:,None]).sum(1).bfloat16()
