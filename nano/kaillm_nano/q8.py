"""GGUF Q8_0 W8A16. Keep signed FP16 scales and int8 codes in original blocks."""
import torch
import triton
import triton.language as tl


@triton.jit
def _mm(X, Codes, Scales, Y, M, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(K // BK):
        d = i * BK + tl.arange(0, BK)
        x = tl.load(X + rows[:, None]*K + d[None, :], rows[:, None] < M, 0)
        # One scale per 32 weights, two bytes of scale followed by 32 codes.
        groups = cols[:, None] * (K//32) + i * (BK//32) + tl.arange(0, BK//32)[None, :]
        scales = tl.load(Scales + groups * 17, cols[:, None] < N, 0.).to(tl.float32)
        offsets = groups[:, :, None] * 34 + 2 + tl.arange(0, 32)[None, None, :]
        values = tl.load(Codes + offsets, cols[:, None, None] < N, 0).to(tl.float32)
        w = tl.reshape(values * scales[:, :, None], (BN, BK)).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + rows[:, None]*N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))


class Q8:
    def __init__(self, blocks):
        if (blocks.ndim != 3 or blocks.shape[2] != 34 or not blocks.is_cuda
                or blocks.dtype != torch.int8 or not blocks.is_contiguous()):
            raise ValueError("Q8_0 expects contiguous CUDA int8 [N,K/32,34]")
        self.blocks = blocks
        self.n, self.k = len(blocks), blocks.shape[1]*32
        self.saved = self.n*self.k*2 - blocks.numel()

    def __len__(self):
        return self.n

    def __getitem__(self, ids):
        # Unpack only the rows actually used by the embedding lookup.
        selected = self.blocks[ids].contiguous()
        scales = selected.view(torch.float16)[..., :1].float()
        return (selected[..., 2:].float()*scales).flatten(-2).bfloat16()

    def linear(self, x):
        if x.shape[-1] != self.k or x.device != self.blocks.device:
            raise ValueError("incompatible Q8_0 input")
        x = x.bfloat16().contiguous()
        m = x.numel() // self.k
        y = torch.empty((*x.shape[:-1], self.n),device=x.device,dtype=torch.bfloat16)
        bm = 16 if m <= 16 else 64
        bk = 64 if self.k % 64 == 0 else 32
        if m:
            with torch.cuda.device(x.device):
                _mm[(triton.cdiv(m,bm),triton.cdiv(self.n,64))](
                    x,self.blocks,self.blocks.view(torch.float16),y,m,self.n,self.k,
                    bm,64,bk,num_warps=4,num_stages=2)
        return y
