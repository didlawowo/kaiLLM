"""Exercise the actual ML5 metadata class with two interleaved request streams."""
import torch
from .formats import pack, unpack
from .paged import from_ml5_metadata, views


def check(args):
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa import SparseMQAMetadata
    table = torch.tensor([[2,0],[3,1]],device="cuda",dtype=torch.int32)
    backing = torch.full((4,1,65,528),217,device="cuda",dtype=torch.uint8)
    cache = backing[:,:,:64]
    data = torch.randn(2,66,512,device="cuda",dtype=torch.bfloat16)
    keys = torch.randn(2,66,128,device="cuda",dtype=torch.bfloat16)
    ref = torch.from_numpy(unpack(pack(data.float().cpu().numpy()))).cuda()
    peak = 0.
    for start, end in [(0,63),(63,65),(65,66)]:
        req = torch.arange(2,device="cuda").repeat_interleave(end-start)
        pos = torch.arange(start,end,device="cuda").repeat(2)
        n = len(pos)
        slots = table[req,pos//64].long()*64 + pos%64
        meta = SparseMQAMetadata(num_actual_tokens=n,block_table=table,
                                 slot_mapping=slots,token_to_req=req.int())
        q = torch.randn(n+1,8,256,device="cuda",dtype=torch.bfloat16)
        iq = torch.randn(n,4,128,device="cuda",dtype=torch.bfloat16)
        w = torch.randn(n,4,device="cuda")/128**.5/2
        k,v = data[req,pos].chunk(2,-1)
        out, ids = from_ml5_metadata(cache,meta,pos,q,k,v,iq,keys[req,pos],w,128)
        assert not out[-1].count_nonzero().item()
        assert (ids>=0).sum(-1).equal(pos+1)
        expected = torch.arange(128,device="cuda")[None,:] <= pos[:,None]
        assert torch.equal((ids[:,:128] >= 0),expected)
        assert not (ids > pos[:,None]).any().item()
        for r in range(2):
            subset = req==r
            logits = (q[:-1][subset].float() @ ref[r,:end,:256].T)/16
            mask = torch.arange(end,device="cuda")[None,:] > pos[subset,None]
            dense = logits.masked_fill(mask[:,None,:],-torch.inf).softmax(-1) @ ref[r,:end,256:]
            peak = max(peak,float((out[:-1][subset].float()-dense).abs().max()))
            torch.testing.assert_close(out[:-1][subset].float(),dense,rtol=.01,atol=.002)
    _,stored = views(cache[:,0])
    torch.testing.assert_close(stored[table.long()].reshape(2,128,128)[:,:66],keys,rtol=0,atol=0)
    assert (backing[:,:,64] == 217).all().item()
    return dict(max_abs=peak,requests=2,tokens=132,row_bytes=528)
