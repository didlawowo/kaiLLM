"""Two-stage Nano engine using the layout of the GGUF trunk directly."""
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .draft import q8_experts
from .gdp import GDP
from .graphs import DecodeGraphs, DraftGraphs, context_bound, verification_indices
from .timings import DecodeTimings
from .moe import SplitExperts
from .mtp import EXPERT, load as load_mtp
from .paged import forward
from .placement import orders
from .q8 import Q8
from .routes import Routes, validate_order
from .weights import dense, load_matrix, expert_batches, layout, placement, read

LOG = logging.getLogger("nano")
GIB = 1 << 30


def rms(x, weight, eps):
    x = x.float()
    return (x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*weight).bfloat16()


def activation(x):
    return (16*torch.tanh(x.float()/16)).bfloat16().relu().square()


class Block:
    def __init__(self, tensors, device, args, settings, draft=False):
        self.device = device
        self.tiled = args.tiled_attention
        self.tiled_indexer = args.tiled_indexer
        self.eps, self.norm_eps, self.scale = settings
        # Router and index scores use FP32 linear algebra. Keep their reference path.
        self.w = {
            k:load_matrix(v,device,args.linears)
            if k.startswith(("attn_q","attn_k","attn_v","attn_output","attn_gate",
                             "ffn_up","ffn_down","ffn_latent_","ssm_alpha","ssm_beta",
                             "indexer.attn_","nextn.eh_proj"))
            else dense(v,device)
            for k,v in tensors.items() if k not in EXPERT
        }
        # dense() already makes F16/F32 constants FP32. Convert Q8 constants
        # through the original BF16 representation once, before placement.
        for key in ("ssm_conv1d","ssm_a","ssm_dt.bias","ffn_gate_inp","indexer.proj",
                    "indexer.q_norm","indexer.q_norm.bias","indexer.k_norm",
                    "indexer.k_norm.bias","hc_attn_mix","hc_ffn_mix"):
            if key in self.w:
                self.w[key] = self.w[key].float()
        self.pair = {k:tensors[k] for k in EXPERT if k in tensors}
        self.experts = None
        self.timings = None  # draft timing surrounds each proposal outside graph replay
        self.route_counter = None
        if self.pair and len(self.pair)!=2:
            raise ValueError("unpaired routed matrices")
        if draft:
            # Validated by load_mtp before allocating either model. Use the
            # same lossless repack and Marlin activation as the trunk. The
            # draft stays entirely on GPU1 with no UVA or routing remap.
            if self.pair[EXPERT[0]].tensor_type.name=="MXFP4":
                with torch.cuda.device(device):
                    self.experts = SplitExperts(range(512),512,
                                                expert_batches(self.pair,device),0)
            else:
                for name,t in self.pair.items():
                    self.w[name] = torch.from_numpy(t.data.view(np.int8)).to(device).contiguous()
            self.pair.clear()
        if "ssm_a" in self.w:
            self.gdp = GDP(args.places,device,0 if draft else args.mtp)
        else:
            self.gdp = None
            self.rows = torch.empty(args.places*(args.ctx//64),64,528,dtype=torch.uint8,device=device)

    def linear(self, x, name):
        w = self.w[name]
        if isinstance(w,Q8):
            if self.timings is not None and self.timings.chunk is not None:
                with self.timings.span("q8_linear",self.device):
                    return w.linear(x)
            return w.linear(x)
        return F.linear(x.to(w.dtype),w).bfloat16()

    def mixer(self, x, batch, snapshot=False):
        slots, t, table, req, pos, addresses, context = batch
        if self.gdp:
            return self.gdp(x,slots,t,self.w,self.linear,self.eps,snapshot)
        def norm(y,key):
            return F.layer_norm(y.float(),(y.shape[-1],),self.w[key],
                                self.w[key+".bias"],self.norm_eps).bfloat16()
        iq = self.linear(norm(x,"indexer.q_norm"),"indexer.attn_q_b").view(-1,4,128)
        ik = norm(self.linear(x,"indexer.attn_k"),"indexer.k_norm")
        weights = F.linear(x.float(),self.w["indexer.proj"])*(512**-.5)
        q,k,v = [self.linear(x,"attn_"+p) for p in "qkv"]
        result,_ = forward(self.rows,table,addresses,req,pos,q.view(-1,16,256),k,v,
                           iq,ik,weights,context,tiled=self.tiled,timings=self.timings,
                           query_width=t if self.tiled_indexer else 1)
        return self.linear(result.flatten(1),"attn_output")

    def ffn(self,x,shortcut=None,decode=False):
        if shortcut is None:
            return self.linear(activation(self.linear(x,"ffn_up")),"ffn_down")
        score = F.linear(shortcut.float(),self.w["ffn_gate_inp"]).sigmoid()
        ids = (score+self.w["exp_probs_b.bias"]).topk(10).indices
        if self.timings is not None and self.timings.chunk is not None:
            self.timings.chunk.observe(self.experts,ids)
        if self.route_counter is not None:
            pre,dec,one = self.route_counter
            flat = ids.reshape(-1)
            (dec if decode else pre).scatter_add_(0,flat,one.expand_as(flat))
        weights = score.gather(1,ids)
        weights = weights * (self.scale / weights.sum(-1,keepdim=True).clamp_min(1e-20))
        latent = self.linear(shortcut,"ffn_latent_down")
        if self.experts is None:
            y = q8_experts(latent,self.w,weights,ids.int())
        else:
            y = self.experts(latent,weights,ids.int(),self.timings)
        y = self.linear(rms(y,self.w["ffn_routed_norm"],self.eps),"ffn_latent_up")
        shared = self.linear(activation(self.linear(x,"ffn_up_shexp")),"ffn_down_shexp")
        return y+shared

    def __call__(self,streams,batch,snapshot,decode):
        def read_stream(branch,norm):
            weights = self.w["hc_"+branch+"_read"].view(1,3,1)
            return rms((streams*weights).sum(1),self.w[norm],self.eps)
        def update(branch,delta):
            mix = self.w["hc_"+branch+"_mix"].view(3,3)
            return mix @ streams + self.w["hc_"+branch+"_write"].view(1,3,1)*delta[:,None,:].float()
        shortcut = read_stream("moe","ffn_pre_exp_norm") if self.experts is not None else None
        x = read_stream("attn","attn_norm")
        with self.timings.span("gdp" if self.gdp else "attention",self.device):
            mixed = self.mixer(x,batch,snapshot)
        streams = update("attn",mixed)
        if "ffn_norm" in self.w:
            with self.timings.span("ffn_total",self.device):
                streams = update("ffn",self.ffn(read_stream("ffn","ffn_norm"),shortcut,decode))
        return streams

    def draft(self,embed,hidden,batch):
        def norm(x,name):
            return rms(x,self.w[name],self.eps)
        eh = torch.cat((norm(embed,"nextn.enorm"),norm(hidden,"nextn.hnorm")),dim=-1)
        x = self.linear(eh,"nextn.eh_proj")
        residual = x + self.mixer(norm(x,"attn_norm"),batch)
        cur = norm(residual,"ffn_norm")
        shortcut = norm(x,"ffn_pre_exp_norm") if "ffn_pre_exp_norm" in self.w else cur
        return norm(residual+self.ffn(cur,shortcut),"nextn.shared_head_norm")


def check_host(needed):
    limits = []
    root = Path("/sys/fs/cgroup")
    if (root/"memory.max").exists():
        limit = (root/"memory.max").read_text().strip()
        if limit!="max":
            limits.append(int(limit)-int((root/"memory.current").read_text()))
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            limits.append(int(line.split()[1])*1024)
    if not limits or min(limits)<needed+2*GIB:
        raise MemoryError(f"insufficient host headroom for {needed/GIB:.2f} GiB pinned")


class Engine:
    @torch.inference_mode()
    def __init__(self,args):
        if torch.cuda.device_count()!=2:
            raise RuntimeError("expose exactly two authorized GPUs")
        torch.backends.cuda.matmul.allow_tf32=False
        mtp_info = None
        if args.mtp:
            draft_tensors,mtp_info = load_mtp(args.mtp_gguf)
            LOG.info("MTP inventory %s",json.dumps(mtp_info,sort_keys=True))
        fields,root,layers = read(args.gguf)
        if fields.get("general.architecture")!="nemochonk":
            raise ValueError("expected nemochonk GGUF")
        if fields.get("nemochonk.router_bias_space","score")!="score":
            raise ValueError("only score-space router bias is supported")
        ranks = layout(layers)
        self.eps = float(fields["nemochonk.attention.layer_norm_rms_epsilon"])
        settings = (self.eps,float(fields["nemochonk.attention.layer_norm_epsilon"]),
                    float(fields.get("nemochonk.expert_weights_scale",3.16)))
        self.args = args
        self.timings = DecodeTimings(args.timing_window,args.prefill_window)
        self.devices = [torch.device("cuda",r) for r in range(2)]
        self.tables = [torch.arange(args.places*(args.ctx//64),dtype=torch.int32,
                                    device=d).view(args.places,-1) for d in self.devices]
        self.embed = load_matrix(root["token_embd"],self.devices[0],args.linears)
        self.head = load_matrix(root["output"],self.devices[1],args.linears)
        self.final = dense(root["hc_head_read"],self.devices[1]).float().view(1,3,1)
        self.norm = dense(root["output_norm"],self.devices[1])
        self.blocks = [Block(layers[i],self.devices[r],args,settings) for i,r in enumerate(ranks)]
        for layer in self.blocks:
            layer.timings = self.timings
            if layer.gdp:
                layer.gdp.timings = self.timings
        self.stages = [[layer for layer in self.blocks if layer.device==d] for d in self.devices]
        self.graphs = DecodeGraphs(not args.no_graph,args.graph_cache_size)
        self.draft_graphs = DraftGraphs(bool(args.mtp and args.draft_graph and not args.no_graph),args.graph_cache_size)
        self.draft = None
        if args.mtp:
            device = self.devices[1]
            before = torch.cuda.memory_allocated(device)
            self.draft = Block(draft_tensors,device,args,settings,True)
            del draft_tensors
            mtp_info["allocated_bytes"] = torch.cuda.memory_allocated(device)-before
            mtp_info["expert_gpu_bytes"] = (
                self.draft.experts.storage_bytes if self.draft.experts is not None
                else sum(self.draft.w[k].numel() for k in EXPERT))
        # Account for the prompt checkpoint before sizing the hot expert pool.
        self.snapshots = []
        if args.prefix_cache:
            for layer in self.blocks:
                if layer.gdp:
                    for src in (layer.gdp.state,layer.gdp.conv):
                        self.snapshots.append((src,torch.empty_like(src)))
        profile = json.loads(Path(args.profile).read_text()) if args.profile else {}
        moe_ids = [i for i,b in enumerate(self.blocks) if b.pair]
        if args.placement:
            profile = orders(args.placement,moe_ids,args.placement_phase)
        if not isinstance(profile,dict) or set(profile)-{str(i) for i in moe_ids}:
            raise ValueError("profile must map trunk MoE block numbers to expert permutations")
        for order in profile.values():
            validate_order(order)
        placement_ids = {}
        plans = []
        free_before_placement = []
        for d in self.devices:
            with torch.cuda.device(d):
                torch.cuda.empty_cache()
                free = torch.cuda.mem_get_info()[0]
                free_before_placement.append(free)
                plans.append(placement(free,int(args.reserve_gib*GIB),14,args.hot))
        needed = sum(n for _,n in plans)
        if needed>args.host_gib*GIB:
            raise MemoryError(f"need {needed/GIB:.2f} GiB pinned, limit {args.host_gib}")
        check_host(needed)
        LOG.info("placement %s, pinned %.2f GiB",plans,needed/GIB)
        for i,block in enumerate(self.blocks):
            if not block.pair:
                continue
            with torch.cuda.device(block.device):
                count,budget = plans[ranks[i]]
                order = profile.get(str(i),list(range(512)))
                placement_ids[i] = order[:count]
                block.experts = SplitExperts(placement_ids[i],512,expert_batches(block.pair,block.device),budget//14)
                block.experts.layer = i
                block.pair.clear()
                LOG.info("Marlin block %d ready on %s",i,block.device)
        self.routes = Routes(self.blocks,placement_ids) if args.profile_routes else None
        matrices = [self.embed,self.head]
        for block in self.blocks + ([self.draft] if self.draft else []):
            matrices.extend(block.w.values())
        for matrix in matrices:
            if isinstance(matrix,Q8):
                matrix.gemv = not args.no_q8_gemv
        saved = [sum(w.saved for w in matrices if isinstance(w,Q8) and w.blocks.device==d)
                 for d in self.devices]
        checkpoint_bytes = [sum(x.numel()*x.element_size() for _,x in self.snapshots
                                if x.device == d) for d in self.devices]
        self.stats = dict(
            mtp_info=mtp_info,free_before_placement=free_before_placement,
            tiled_attention=args.tiled_attention,tiled_indexer=args.tiled_indexer,
            mixed_prefill_tokens=args.mixed_prefill_tokens,
            attention_blocks=[i for i,b in enumerate(self.blocks) if b.gdp is None],
            pipeline_streams=args.pipeline_streams,prefill_join_ms=args.prefill_join_ms,
            pipeline_prefill=args.pipeline_prefill and not args.mtp,
            prefill_window=args.prefill_window,placement_phase=args.placement_phase if args.placement else None,
            draft_graphs=self.draft_graphs.stats,
            graphs=self.graphs.stats,q8_gemv=args.linears=="q8_0" and not args.no_q8_gemv,
            moe_blocks=moe_ids,timing_window=args.timing_window,profile_routes=args.profile_routes,
            prefix_snapshot_bytes=checkpoint_bytes,linears=args.linears,q8_saved_bytes=saved,
            hot=[n for n,_ in plans],pinned_bytes=needed,
            allocated=[torch.cuda.memory_allocated(d) for d in self.devices])

        self.refresh_memory()

    def refresh_memory(self):
        # Worker thread only, outside capture. Include allocator reservation
        # and driver-visible free space, not just live PyTorch tensors.
        self.stats["memory"] = [
            dict(allocated=torch.cuda.memory_allocated(d),reserved=torch.cuda.memory_reserved(d),
                 peak_allocated=torch.cuda.max_memory_allocated(d),
                 peak_reserved=torch.cuda.max_memory_reserved(d),free=torch.cuda.mem_get_info(d)[0])
            for d in self.devices]

    def batch(self,rank,places,starts,t):
        device = self.devices[rank]
        slots = torch.tensor(places,device=device,dtype=torch.long)
        req = slots.repeat_interleave(t)
        pos = (torch.tensor(starts,device=device)[:,None]+torch.arange(t,device=device)).flatten()
        # Bound Triton variants and the number of short-lived allocation sizes.
        context = context_bound(starts,t,self.args.ctx)
        return slots,t,self.tables[rank],req,pos,req*self.args.ctx+pos,context

    def save_prompt(self,place):
        for state,backup in self.snapshots:
            backup[place].copy_(state[place])

    def restore_prompt(self,place):
        for state,backup in self.snapshots:
            state[place].copy_(backup[place])

    def reset(self,place):
        for layer in self.blocks:
            if layer.gdp:
                layer.gdp.state[place].zero_()
                layer.gdp.conv[place].zero_()

    def trunk(self,places,starts,tokens,snapshot=False,decode=False):
        if self.routes is None:
            return self._trunk(places,starts,tokens,snapshot,decode)
        with self.routes.lock:
            return self._trunk(places,starts,tokens,snapshot,decode)

    def _trunk(self,places,starts,tokens,snapshot,decode):
        if decode and self.graphs.stats["enabled"]:
            width = tokens.shape[1]
            if snapshot != (width>1) or not 1<=width<=self.args.mtp+1:
                raise ValueError("invalid decode graph verification width")
            return self.graphs.run(self,places,starts,tokens,width)
        data = tokens
        for rank,device in enumerate(self.devices):
            with torch.cuda.device(device):
                batch = self.batch(rank,places,starts,tokens.shape[1])
                if self.timings.chunk is None:
                    data = self.stage(rank,data.to(device),batch,snapshot,decode)
                else:
                    if rank==1:
                        with self.timings.span("handoff",device):
                            data = data.to(device)
                    else:
                        data = data.to(device)
                    with self.timings.span(f"stage{rank}",device):
                        data = self.stage(rank,data,batch,snapshot,decode)
                    with self.timings.span("histogram",device):
                        self.timings.chunk.flush(device)
        return data

    def pipeline_stage(self,rank,data,batch):
        device = self.devices[rank]
        with torch.cuda.device(device):
            with self.timings.prefill_span(f"stage{rank}",device):
                out = self.stage(rank,data,batch,False,False)
            if self.timings.chunk is not None:
                with self.timings.span("histogram",device):
                    self.timings.chunk.flush(device)
            return out

    def stage(self,rank,data,batch,snapshot,decode):
        streams = (self.embed[data].reshape(-1,1,3072).float().expand(-1,3,-1)
                   if rank==0 else data)
        for layer in self.stages[rank]:
            streams = layer(streams,batch,snapshot,decode)
        if rank==0:
            return streams
        return rms((streams*self.final).sum(1),self.norm,self.eps).view(len(batch[0]),batch[1],3072)

    def commit(self,slots,lengths,width):
        for device,layers in zip(self.devices,self.stages,strict=True):
            with torch.cuda.device(device):
                active,accepted = torch.tensor([slots,lengths],device=device).unbind()
                rows = torch.arange(len(slots),device=device)
                last,conv = verification_indices(rows,accepted,width,torch.arange(3,device=device))
                for layer in layers:
                    if layer.gdp:
                        layer.gdp.commit(active,last,conv)

    def project(self,h):
        with self.timings.span("lm_head",h.device):
            if isinstance(self.head,Q8):
                return self.head.linear(h).float()
            return F.linear(h.to(self.head.dtype),self.head).float()

    def predict(self,places,starts,tokens,hidden,*,proposal=False):
        b,t = tokens.shape
        embed = self.embed[tokens.to(self.devices[0])].reshape(-1,3072).to(self.devices[1])
        with torch.cuda.device(self.devices[1]), self.timings.span("mtp_draft",self.devices[1]):
            if proposal and t==1 and self.draft_graphs.stats["enabled"]:
                return self.draft_graphs.run(self,places,starts,embed,hidden)
            return self.draft.draft(embed,hidden.reshape(-1,3072),
                                    self.batch(1,places,starts,t)).view(b,t,3072)
