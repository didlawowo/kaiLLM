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


@triton.jit
def _gemv(X, Codes, Scales, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          GROUPS: tl.constexpr, ROWS: tl.constexpr):
    # One CTA per output channel. Reuse each weight across the active
    # input rows. Cap the tile for wide FFN projections.
    col = tl.program_id(0)
    lane = tl.arange(0, 32)
    rows = tl.arange(0, ROWS)
    acc = tl.zeros((ROWS,), tl.float32)
    for base in range(0, K // 32, GROUPS):
        g = base + tl.arange(0, GROUPS)
        valid = g < K // 32
        block = col * (K // 32) + g
        scales = tl.load(Scales + block * 17, valid, 0.).to(tl.float32)
        codes = tl.load(Codes + block[:, None] * 34 + 2 + lane[None, :],
                        valid[:, None], 0).to(tl.float32)
        # Match the BF16 weight rounding in _mm before FP32 accumulation.
        w = (codes * scales[:, None]).to(tl.bfloat16).to(tl.float32)
        for row in tl.static_range(M):
            x = tl.load(X + row*K + g[:, None]*32 + lane[None, :],
                        valid[:, None], 0).to(tl.float32)
            value = tl.sum(tl.sum(x * w, axis=1), axis=0)
            acc += tl.where(rows == row, value, 0.)
    tl.store(Y + rows*N + col, acc, rows < M)


class Q8:
    def __init__(self, blocks):
        if (blocks.ndim != 3 or blocks.shape[2] != 34 or not blocks.is_cuda
                or blocks.dtype != torch.int8 or not blocks.is_contiguous()):
            raise ValueError("Q8_0 expects contiguous CUDA int8 [N,K/32,34]")
        self.blocks = blocks
        self.gemv = True
        self.n, self.k = len(blocks), blocks.shape[1]*32
        self.saved = self.n*self.k*2 - blocks.numel()

    def __len__(self):
        return self.n

    def __getitem__(self, ids):
        # Unpack only the rows actually used by the embedding lookup.
        selected = self.blocks[ids].contiguous()
        scales = selected.view(torch.float16)[..., :1].float()
        return (selected[..., 2:].float()*scales).flatten(-2).bfloat16()

    def linear(self, x, *, force_mm=False):
        if x.shape[-1] != self.k or x.device != self.blocks.device:
            raise ValueError("incompatible Q8_0 input")
        x = x.bfloat16().contiguous()
        m = x.numel() // self.k
        y = torch.empty((*x.shape[:-1], self.n),device=x.device,dtype=torch.bfloat16)
        bm = 16 if m <= 16 else 64
        bk = 64 if self.k % 64 == 0 else 32
        if m:
            with torch.cuda.device(x.device):
                if self.gemv and not force_mm and m <= 4:
                    _gemv[(self.n,)](x,self.blocks,self.blocks.view(torch.float16),y,
                                      m,self.n,self.k,min(128,triton.next_power_of_2(self.k//32)),
                                      triton.next_power_of_2(m),num_warps=4,num_stages=1)
                    return y
                _mm[(triton.cdiv(m,bm),triton.cdiv(self.n,64))](
                    x,self.blocks,self.blocks.view(torch.float16),y,m,self.n,self.k,
                    bm,64,bk,num_warps=4,num_stages=2)
        return y
