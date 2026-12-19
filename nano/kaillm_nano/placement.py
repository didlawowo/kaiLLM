"""Rank experts from a training snapshot and score on disjoint test traffic."""
import argparse
import json
from pathlib import Path

from .profile import delta, rank, save
from .routes import EXPERTS, PHASES, summarize


def read_snapshot(path):
    s = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(s,dict) or not isinstance(s.get("run_id"),str) or not s["run_id"]
            or type(s.get("requests")) is not int or s["requests"]<0
            or not isinstance(s.get("counts"),dict) or len(s["counts"])!=28
            or not isinstance(s.get("hot"),dict) or s["hot"].keys()!=s["counts"].keys()):
        raise ValueError(f"{path}: expected a /v1/expert-routes snapshot")
    totals = set()
    for layer,parts in s["counts"].items():
        ids = s["hot"][layer]
        if (layer not in {str(i) for i in range(40)} or not isinstance(parts,dict)
                or not isinstance(ids,list) or any(type(i) is not int or not 0<=i<EXPERTS for i in ids)
                or len(set(ids))!=len(ids)):
            raise ValueError(f"{path}: invalid layer or hot IDs for {layer}")
        for phase in PHASES:
            row = parts.get(phase)
            if (not isinstance(row,list) or len(row)!=EXPERTS
                    or any(type(i) is not int or i<0 for i in row) or sum(row)%10):
                raise ValueError(f"{path}: invalid histogram for {layer}/{phase}")
        totals.add(tuple(sum(parts[p]) for p in PHASES))
    if len(totals)!=1:
        raise ValueError(f"{path}: inconsistent top-10 totals across layers")
    return s


def orders(path,layers,phase):
    s = read_snapshot(path)
    if set(s["counts"])!={str(i) for i in layers}:
        raise ValueError("placement and checkpoint have different MoE layers")
    return rank(s["counts"],phase)


def interval(before,after):
    requests = after["requests"]-before["requests"]
    if requests<=0:
        raise ValueError("expected a later snapshot with new requests")
    return dict(after,requests=requests,counts=delta(before,after,requests))


def score(train,test,phase,budgets=None):
    if train["counts"].keys()!=test["counts"].keys():
        raise ValueError("train/test MoE layers differ")
    order = rank(train["counts"],phase)
    if budgets is not None and (len(budgets)!=2 or any(not 0<=n<=EXPERTS for n in budgets)):
        raise ValueError("two hot budgets in 0..512 required")
    # Same split as weights.layout: first 14 MoE layers on device zero.
    hot = {k:order[k][:(budgets[i//14] if budgets is not None else len(test["hot"][k]))]
           for i,k in enumerate(sorted(order,key=int))}
    old = summarize(test["counts"],test["hot"])
    new = summarize(test["counts"],hot)
    def metric(report):
        return report if phase=="all" else report[phase]
    observed,expected = metric(old),metric(new)
    if not expected["routes"]:
        raise ValueError(f"no {phase} routes on test")
    def fractions(report):
        return {p:report[p]["cold_fraction"] for p in PHASES}
    return dict(phase=phase,hot_per_gpu=budgets,by_phase=fractions(new),
                baseline_by_phase=fractions(old),train_requests=train["requests"],test_requests=test["requests"],
                baseline_cold_fraction=observed["cold_fraction"],
                cold_fraction=expected["cold_fraction"],cold_routes=expected["cold_routes"],
                routes=expected["routes"],
                layers={k:dict(hot_experts=len(hot[k]),
                               by_phase=fractions(v),
                               baseline_cold_fraction=metric(old["layers"][k])["cold_fraction"],
                               **{name:metric(v)[name] for name in ("routes","cold_routes","cold_fraction")})
                        for k,v in new["layers"].items()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train",type=Path)
    p.add_argument("test",type=Path)
    p.add_argument("--before",type=Path,help="exclude traffic before training")
    p.add_argument("--save-train",type=Path,help="save isolated training counters for --placement")
    p.add_argument("--phase",choices=(*PHASES,"all"),default="decode")
    p.add_argument("--hot-per-gpu",type=int,nargs=2,metavar=("GPU0","GPU1"),
                   help="override simulated hot experts per layer, baseline stays as recorded")
    args = p.parse_args(argv)
    try:
        train,test = read_snapshot(args.train),read_snapshot(args.test)
        cumulative = train["run_id"]==test["run_id"]
        # Subtract the original training endpoint, before trimming warmup.
        if cumulative:
            test = interval(train,test)
        if args.before:
            train = interval(read_snapshot(args.before),train)
        report = score(train,test,args.phase,args.hot_per_gpu)
        if args.save_train:
            if args.save_train.resolve() in {x.resolve() for x in (args.train,args.test,args.before) if x}:
                raise ValueError("save-train must not overwrite an input snapshot")
            save(args.save_train,train)
        print(json.dumps(dict(report,cumulative=cumulative)))
    except (ValueError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
