"""Isolated greedy concurrency check against a running Nano text endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from threading import Barrier
import time
from urllib.request import Request, urlopen
from uuid import uuid4


def stream(req,timeout,barrier):
    barrier.wait(timeout=timeout)
    started = time.perf_counter()
    first = usage = finish = None
    text_times = []
    digest = sha256()
    done = False
    with urlopen(req,timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip()==b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event["choices"]:
                choice = event["choices"][0]
                now = time.perf_counter()
                if first is None:
                    first = now
                if choice["text"]:
                    text_times.append(now)
                digest.update(choice["text"].encode())
                finish = choice["finish_reason"]
            if event.get("usage"):
                usage = event["usage"]
    end = time.perf_counter()
    if not done or first is None or not usage or finish not in ("length","stop"):
        raise ValueError("incomplete generation")
    count = usage["completion_tokens"]
    gaps = sorted(1000*(b-a) for a,b in zip(text_times,text_times[1:]))
    return dict(prompt=usage["prompt_tokens"],generated=count,finish=finish,
                first_text_ms=1000*(text_times[0]-started) if text_times else None,
                p95_text_gap_ms=gaps[math.ceil(.95*len(gaps))-1] if gaps else None,
                max_text_gap_ms=gaps[-1] if gaps else None,
                ttft_ms=1000*(first-started),text_sha256=digest.hexdigest(),
                decode_tps=(count-1)/(end-first) if end>first else None,
                first=first,end=end)


def delta(old,new,keys):
    return {k:new.get(k,0)-old.get(k,0) for k in keys}


def profile_delta(before,after):
    """Exclude earlier trials even if their steps are still in rolling windows."""
    result = {}
    for phase,shapes in after.items():
        result[phase] = {}
        for shape,row in shapes.items():
            previous = before.get(phase,{}).get(shape,{})
            steps = row["steps"]-previous.get("steps",0)
            if steps<0:
                raise RuntimeError("profiling counters reset during trial")
            if steps:
                def means(key):
                    values = delta(previous.get(key,{}),row[key],row[key])
                    return {k:v/steps for k,v in values.items()}
                result[phase][shape] = dict(steps=steps,mean_ms=means("ms"),
                                             mean_per_step=means("experts"))
    return result


def settled_timings(get):
    for _ in range(101):
        timings = get("/v1/timings")
        if not timings.get("pending") and not timings.get("prefill",{}).get("pending"):
            return timings
        time.sleep(.01)
    raise RuntimeError("profiling samples still pending at trial boundary")


def trial(args,inputs,context):
    base = args.url.rstrip("/")
    endpoint = getattr(args,"generation_url",None) or base+"/v1/completions"
    key_env = getattr(args,"api_key_env",None)
    if key_env and not os.getenv(key_env):
        raise ValueError(f"missing generation API key in {key_env}")
    batch = len(inputs)
    def get(path):
        with urlopen(base+path,timeout=args.timeout) as response:
            return json.load(response)
    before = get("/health")
    if context>before["ctx"] or batch>before["places"]:
        raise ValueError("requested context or concurrency exceeds server capacity")
    prompt = context-args.output
    if prompt<=0 or any(len(ids)<prompt for ids in inputs):
        raise ValueError("need context minus max output IDs per input")
    if len({tuple(ids[:prompt]) for ids in inputs})!=batch:
        raise ValueError("provide distinct prompts at this context length")
    requests = []
    for i,ids in enumerate(inputs):
        limit = args.output-i*args.stagger
        if limit<1:
            raise ValueError("output limits must stay positive")
        body = dict(model=args.model,prompt=ids[:prompt],temperature=0,max_tokens=limit,
                    cache_salt=uuid4().hex,stream=True,stream_options={"include_usage":True})
        req = Request(endpoint,data=json.dumps(body).encode(),
                      headers={"Content-Type":"application/json"})
        if key_env:
            req.add_unredirected_header("Authorization","Bearer "+os.environ[key_env])
        requests.append(req)
    before_profile = settled_timings(get).get("totals",{})
    barrier = Barrier(batch)
    with ThreadPoolExecutor(max_workers=batch) as pool:
        rows = list(pool.map(lambda req:stream(req,args.timeout,barrier),requests))
    start = min(r.pop("first") for r in rows)
    end = max(r.pop("end") for r in rows)
    emitted = sum(r["generated"] for r in rows)
    if any(r["prompt"]!=prompt for r in rows):
        raise RuntimeError("incorrect prompt token count")
    for _ in range(100):
        after = get("/health")
        if (after.get("idle_generated",after["generated"])==after["generated"]
                and after["generated"]>=before["generated"]+emitted):
            break
        time.sleep(.05)
    else:
        raise RuntimeError("server did not become idle")
    counts = delta(before,after,["proposed","accepted","generated","prompt_tokens","mixed_decode_steps","pipelined_chunks"])
    if counts["generated"]!=emitted or counts["prompt_tokens"]!=prompt*batch:
        raise RuntimeError("unexpected traffic, prefix reuse or missing tokens")
    graph = {}
    for key in ("graphs","draft_graphs"):
        old,new = before.get(key,{}),after.get(key,{})
        shapes = new.get("steps_by_shape",{})
        graph[key] = dict(delta(old,new,["captures","replays","evictions"]),
                          resident=new.get("resident"),enabled=new.get("enabled"),
                          steps_by_shape=delta(old.get("steps_by_shape",{}),shapes,shapes))
    def routes(phase):
        if not after.get("expert_routes"):
            return {}
        counts = delta(before["expert_routes"][phase],after["expert_routes"][phase],
                       ["routes","cold_routes"])
        counts["cold_fraction"] = counts["cold_routes"]/counts["routes"] if counts["routes"] else None
        return counts
    for key in ("prefill_by_batch","pipeline_by_batch"):
        counts[key] = delta(before.get(key,{}),after.get(key,{}),after.get(key,{}))
    shapes = after.get("decode_by_shape",{})
    steps = delta(before.get("decode_by_shape",{}),shapes,shapes)
    timings = settled_timings(get)
    return dict(context=context,batch=batch,mtp=after["mtp"],hot=after["hot"],
                decode_by_shape=steps,full_batch_steps=sum(
                    n for k,n in steps.items() if k.startswith(f"{batch}x")) if shapes else None,
                placement_phase=after.get("placement_phase"),sessions=rows,
                aggregate_decode_tps=(emitted-batch)/(end-start) if end>start else None,
                counters=counts,cold=routes("decode"),prefill=routes("prefill"),
                memory=after.get("memory"),**graph,
                trial_profile=profile_delta(before_profile,timings.get("totals",{})),
                timings=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids",nargs="+",type=Path,help="one JSON token ID array per conversation")
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--generation-url",help="exact text completions URL (GET diagnostics still use --url)")
    p.add_argument("--api-key-env",help="name of bearer token environment variable for generation only")
    p.add_argument("--model",default="nemochonk-nano")
    p.add_argument("--contexts",nargs="+",type=int,default=[32768,131072])
    p.add_argument("--batches",nargs="+",type=int,default=[2,4])
    p.add_argument("--output",type=int,default=256)
    p.add_argument("--stagger",type=int,default=0,help="decrease each successive output limit by N")
    p.add_argument("--timeout",type=float,default=7200)
    args = p.parse_args()
    if not 1<=min(args.batches)<=max(args.batches)<=len(args.ids) or args.stagger<0:
        p.error("provide enough inputs and a nonnegative stagger")
    inputs = [json.loads(path.read_text()) for path in args.ids]
    if any(not isinstance(ids,list) or any(type(i)!=int or i<0 for i in ids) for ids in inputs):
        p.error("each input must be an array of nonnegative token IDs")
    for context in args.contexts:
        for batch in args.batches:
            print(json.dumps(trial(args,inputs[:batch],context)),flush=True)


if __name__=="__main__":
    main()
