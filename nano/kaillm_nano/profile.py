"""Generate a --profile JSON on the client from an isolated Nano prompt run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from .routes import EXPERTS, PHASES, summarize


def delta(before,after,requests):
    if (before["run_id"]!=after["run_id"] or before["hot"]!=after["hot"]
            or before["counts"].keys()!=after["counts"].keys()):
        raise ValueError("server or placement changed during collection")
    if after["requests"]-before["requests"]!=requests:
        raise ValueError("unrelated traffic detected, no profile written")
    result = {}
    totals = set()
    for layer,start in before["counts"].items():
        result[layer] = {}
        for phase in PHASES:
            end = after["counts"][layer][phase]
            row = [b-a for a,b in zip(start[phase],end,strict=True)]
            if len(row)!=EXPERTS or any(x<0 for x in row) or sum(row)%10:
                raise ValueError(f"inconsistent route counts for {layer}/{phase}")
            result[layer][phase] = row
        totals.add(tuple(sum(result[layer][p]) for p in PHASES))
    if len(result)!=28 or len(totals)!=1:
        raise ValueError("expected the same number of top-10 assignments in all 28 trunk blocks")
    return result


def rank(counts,phase):
    phases = PHASES if phase=="all" else (phase,)
    order = {}
    for layer,parts in counts.items():
        scores = [sum(parts[p][i] for p in phases) for i in range(EXPERTS)]
        if not any(scores):
            raise ValueError(f"no {phase} routes in layer {layer}, request more generated tokens")
        order[layer] = sorted(range(EXPERTS),key=lambda i:(-scores[i],i))
    return order


def prompts(path):
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row,(str,list)):
                row = {"prompt":row}
            if not isinstance(row,dict) or ("messages" in row)==("prompt" in row):
                raise ValueError(f"expected prompt or messages at line {i}")
            key = "messages" if "messages" in row else "prompt"
            yield {key:row[key]}


def save(path,data):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(data,f,sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def collect(args):
    def call(endpoint,body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(args.url.rstrip("/")+endpoint,data=data,
                      headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=args.timeout) as response:
            return json.load(response)

    def snapshot():
        deadline = time.monotonic()+10
        while True:
            try:
                return call("/v1/expert-routes")
            except HTTPError as exc:
                detail = json.load(exc).get("detail","")
                if exc.code!=409 or "--profile-routes" in detail or time.monotonic()>=deadline:
                    raise RuntimeError(f"cannot collect expert routes: {detail}") from exc
                time.sleep(.1)

    def generate(row):
        endpoint = "/v1/chat/completions" if "messages" in row else "/v1/completions"
        body = dict(row,model=args.model,temperature=0,max_tokens=args.max_tokens,
                    stream=False,cache_salt=uuid4().hex)
        return call(endpoint,body)["usage"]

    if args.prompts.resolve()==args.output.resolve():
        raise ValueError("input and output paths must differ")
    before = snapshot()
    n = 0
    tokens = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        rows = prompts(args.prompts)
        while batch := list(islice(rows,args.concurrency)):
            for usage in executor.map(generate,batch):
                n += 1
                tokens += usage["prompt_tokens"]
    if not n:
        raise ValueError("empty prompt file")
    after = snapshot()
    counts = delta(before,after,n)
    observed = summarize(counts,before["hot"])
    if observed["prefill"]["routes"] != tokens*28*10:
        raise ValueError("incomplete prefill or prefix reuse, no profile written")
    order = rank(counts,args.phase)
    proposed = {layer:ids[:len(before["hot"][layer])] for layer,ids in order.items()}
    estimate = summarize(counts,proposed)
    save(args.output,order)
    return dict(prompts=n,phase=args.phase,profile=str(args.output),
                observed=observed,estimated_same_sample=estimate)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompts",type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--model",default="nemochonk-nano")
    p.add_argument("--max-tokens",type=int,default=128)
    p.add_argument("--phase",choices=["all",*PHASES],default="all")
    p.add_argument("--concurrency",type=int,choices=range(1,9),default=1)
    p.add_argument("--timeout",type=float,default=1800)
    args = p.parse_args()
    if args.max_tokens<1 or args.timeout<=0:
        p.error("positive max-tokens and timeout required")
    print(json.dumps(collect(args)),flush=True)


if __name__=="__main__":
    main()
