"""Offline paired teacher forcing. Both paths consume exactly the same token IDs."""
import argparse
import json
from pathlib import Path
import numpy as np

from .cli import parse


def read_ids(path):
    ids = json.loads(path.read_text())
    if not isinstance(ids,list) or not ids or any(type(i)!=int or i<0 for i in ids):
        raise ValueError("expected a nonempty JSON array of nonnegative token IDs")
    return ids


def compare(a,b,blocked=()):
    if a.shape!=b.shape or a.ndim!=1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid or nonfinite logits")
    delta = np.abs(a-b)
    def best(x):
        scores = x.copy()
        scores[list(blocked)] = -np.inf
        first = int(scores.argmax())
        scores[first] = -np.inf
        second = int(scores.argmax())
        if not np.isfinite(scores[second]):
            raise ValueError("need two allowed tokens")
        return dict(token=first,runner_up=second,margin=float(x[first]-x[second]))
    ref,alt = best(a),best(b)
    i,j = ref["token"],alt["token"]
    return dict(reference=ref,candidate=alt,changed=i!=j,
                logits_a=[float(a[i]),float(a[j])],logits_b=[float(b[i]),float(b[j])],
                max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2,dtype=np.float64))))


def replay(prompt,steps,forced,eos,blocked,forward):
    rows = []
    first = None
    for i in range(steps):
        start = 0 if i==0 else len(prompt)+i-1
        ids = prompt if i==0 else [rows[-1]["fed"]]
        a,b = (forward(slot,start,ids,i==0) for slot in (0,1))
        row = compare(a,b,blocked)
        row.update(offset=i,position=len(prompt)+i,
                   fed=forced[i] if forced is not None else row["reference"]["token"])
        rows.append(row)
        if row["changed"] and first is None:
            first = row
        if row["fed"]==eos:
            break
    return dict(steps=len(rows),first_change=first,
                changed=sum(r["changed"] for r in rows),
                max_abs=max(r["max_abs"] for r in rows),
                max_rms=max(r["rms"] for r in rows),rows=rows)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--prompt-ids",type=Path,required=True)
    parser.add_argument("--force-ids",type=Path)
    parser.add_argument("--variant",choices=["same","chunk","attention","indexer"],required=True)
    parser.add_argument("--candidate-chunk",type=int)
    parser.add_argument("--steps",type=int,default=128)
    parser.add_argument("--no-thinking",action="store_true")
    parser.add_argument("--trace",type=Path)
    opt,rest = parser.parse_known_args()
    args = parse(["serve",*rest])
    if args.places<2 or args.mtp or args.pipeline_prefill or args.prefix_cache:
        parser.error("requires two free slots, MTP off, no pipeline or prefix cache")
    if (opt.variant=="chunk") != (opt.candidate_chunk is not None):
        parser.error("--candidate-chunk required only for chunk variant")
    if opt.candidate_chunk is not None and not 1<=opt.candidate_chunk<=2048:
        parser.error("invalid candidate chunk")
    prompt = read_ids(opt.prompt_ids)
    forced = read_ids(opt.force_ids) if opt.force_ids else None
    steps = min(opt.steps,len(forced)) if forced else opt.steps
    if steps<1 or len(prompt)+steps>args.ctx:
        parser.error("invalid steps or context too short")
    args.no_graph = True
    args.timing_window = args.prefill_window = 0
    args.profile_routes = False
    import torch
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from .engine import Engine
    from .chat import Markers
    tokenizer = MistralTokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.instruct_tokenizer.tokenizer.eos_id
    blocked = ()
    if opt.no_thinking:
        markers = Markers.from_tokenizer(tokenizer)
        blocked = (markers.begin,markers.end)
    with torch.inference_mode():
        engine = Engine(args)
        if max(prompt+(forced or []))>=len(engine.embed):
            parser.error("token outside model vocabulary")
        for slot in (0,1):
            engine.reset(slot)
        modes = [dict(chunk=args.chunk,attention=args.tiled_attention,indexer=args.tiled_indexer)]
        candidate = modes[0].copy()
        if opt.variant=="chunk":
            candidate["chunk"] = opt.candidate_chunk
        elif opt.variant!="same":
            candidate[opt.variant] = not candidate[opt.variant]
        modes.append(candidate)

        def forward(slot,start,ids,prefill):
            mode = modes[slot]
            for block in engine.blocks:
                block.tiled = mode["attention"]
                block.tiled_indexer = mode["indexer"]
            chunk = mode["chunk"]
            for i in range(0,len(ids),chunk):
                tokens = torch.tensor([ids[i:i+chunk]],dtype=torch.long)
                h = engine.trunk([slot],[start+i],tokens,decode=not prefill)
            return engine.project(h[:,-1])[0].float().cpu().numpy()

        report = replay(prompt,steps,forced,eos,blocked,forward)
        rows = report.pop("rows")
        if opt.trace:
            with opt.trace.open("x") as f:
                for row in rows:
                    print(json.dumps(row),file=f)
        report.update(prompt_tokens=len(prompt),modes=modes,hot=engine.stats["hot"],
                      source="provided" if forced else "reference",graphs=False)
        print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
