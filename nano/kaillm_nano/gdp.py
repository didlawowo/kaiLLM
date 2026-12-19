"""NemoChonk's three sequential delta updates, in GGUF update-major order."""
from contextlib import nullcontext
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _recurrence(Q, K, V, B, D, State, Out, Slots, History, T,
                SNAPSHOT: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    v = tl.program_id(2) * 8 + tl.arange(0, 8)
    d = tl.arange(0, 128)
    slot = tl.load(Slots + b)
    offsets = (h * 64 + v[:, None]) * 128 + d[None, :]
    base = State + slot * 196608 + offsets
    s = tl.load(base)
    for i in range(T):
        t = b*T + i
        s = s * tl.load(D + t*24 + h)
        for j in tl.static_range(3):
            step = (t*3 + j)*24 + h
            k = tl.load(K + step*128 + d).to(tl.float32)
            val = tl.load(V + step*64 + v).to(tl.float32)
            beta = tl.load(B + step)
            delta = beta * (val - tl.sum(s*k[None, :], 1))
            s += delta[:, None] * k[None, :]
        q = tl.load(Q + (t*24 + h)*128 + d).to(tl.float32)
        tl.store(Out + (t*24 + h)*64 + v, tl.sum(s*q[None, :], 1) * 0.08838834764831845)
        if SNAPSHOT:
            tl.store(History + t*196608 + offsets, s)
    if not SNAPSHOT:
        tl.store(base, s)


class GDP:
    def __init__(self, places, device, mtp=0):
        self.timings = None
        self.conv = torch.zeros(places,3,16896,device=device,dtype=torch.bfloat16)
        self.state = torch.zeros(places,24,64,128,device=device,dtype=torch.float32)
        # Commit happens before the next target invocation. All verification
        # graphs can share these addresses even when B and width change.
        if mtp:
            self.history = torch.empty(places*(mtp+1),24,64,128,device=device,dtype=torch.float32)
            self.sequences = torch.empty(places*(mtp+4),16896,device=device,dtype=torch.bfloat16)

    def commit(self,slots,last,conv):
        self.state[slots] = self.history[last]
        self.conv[slots] = self.sequences[conv]

    def __call__(self, x, slots, t, w, linear, eps, snapshot):
        b = len(slots)
        qkv = torch.cat([linear(x, "attn_"+p) for p in "qkv"],dim=-1)
        parts = [self.conv[slots],qkv.view(b,t,16896)]
        if snapshot:
            seq = self.sequences[:b*(t+3)].view(b,t+3,16896)
            torch.cat(parts,dim=1,out=seq)
        else:
            seq = torch.cat(parts,dim=1)
            self.conv[slots] = seq[:,-3:]
        kernel = w["ssm_conv1d"].reshape(16896,4)
        mixed = F.silu((seq.unfold(1,4,1).float()*kernel).sum(-1)).reshape(-1,16896)
        q,k,v = mixed.split((3072,9216,4608),dim=-1)
        def norm(y):
            y = y.reshape(-1,128)
            return (y*torch.rsqrt((y*y).sum(-1,keepdim=True)+1e-6)).contiguous()
        q,k = norm(q),norm(k)
        beta = linear(x,"ssm_beta").float().sigmoid().contiguous()
        decay = (w["ssm_a"]*F.softplus(
            linear(x,"ssm_alpha").float()+w["ssm_dt.bias"])).exp().contiguous()
        out = torch.empty(b*t,24,64,dtype=torch.float32,device=x.device)
        history = self.history if snapshot else self.state
        v = v.contiguous()
        with (self.timings.prefill_span("gdp_recurrence",x.device)
              if self.timings is not None else nullcontext()):
            _recurrence[(b,24,8)](q,k,v,beta,decay,self.state,out,slots,
                                  history,t,snapshot,num_warps=2)
        out *= F.silu(linear(x,"attn_gate").float()).view_as(out)
        out *= torch.rsqrt(out.square().mean(-1,keepdim=True)+eps)
        return linear((out.flatten(1)*w["ssm_norm"]).bfloat16(),"attn_output")
