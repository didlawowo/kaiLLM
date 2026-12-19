"""One isolated warm/cold pair on the already running Nano bench."""
import argparse
import json
import time
import urllib.request
import uuid


def run(url, ids, suffix, output, timeout, model):
    def health():
        with urllib.request.urlopen(url+"/health",timeout=timeout) as response:
            return json.load(response)

    status = health()
    if not status.get("prefix_cache"):
        raise ValueError("start the server with --prefix-cache")
    if len(ids)+len(suffix)+output > status["ctx"]:
        raise ValueError("prompt + suffix + output exceeds --ctx")

    def generate(tokens, limit, salt):
        body = dict(model=model,prompt=tokens,max_tokens=limit,temperature=0,
                    cache_salt=salt,stream=True,stream_options={"include_usage":True})
        req = urllib.request.Request(url+"/v1/completions",data=json.dumps(body).encode(),
                                     headers={"Content-Type":"application/json"})
        text = []
        usage = None
        first = None
        start = time.perf_counter()
        with urllib.request.urlopen(req,timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip()==b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                if event["choices"]:
                    if first is None:
                        first = time.perf_counter()-start
                    text.append(event["choices"][0]["text"])
                if event.get("usage"):
                    usage = event["usage"]
        if first is None or usage is None:
            raise RuntimeError("incomplete streaming response")
        return "".join(text),dict(first_event_ms=round(first*1000,2),
                                  cached=usage["prompt_tokens_details"]["cached_tokens"],
                                  generated=usage["completion_tokens"])

    salt = uuid.uuid4().hex
    # A single emitted token leaves the state exactly at the prompt boundary.
    _,prime = generate(ids,1,salt)
    warm_text,warm = generate(ids+suffix,output,salt)
    cold_text,cold = generate(ids+suffix,output,uuid.uuid4().hex)
    same = warm_text==cold_text and warm["generated"]==cold["generated"]
    return dict(ok=same and warm["cached"]==len(ids) and not cold["cached"]
                and not prime["cached"],same_text=same,prime=prime,warm=warm,cold=cold,
                prefix=len(ids),suffix=len(suffix),mtp=status["mtp"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids",help="local JSON array of valid integer prompt IDs")
    parser.add_argument("--prefix",type=int,default=90000)
    parser.add_argument("--suffix",type=int,default=256)
    parser.add_argument("--output",type=int,default=32)
    parser.add_argument("--timeout",type=float,default=1800)
    parser.add_argument("--model",default="nemochonk-nano")
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with open(args.ids,encoding="utf-8") as f:
        ids = json.load(f)
    end = args.prefix+args.suffix
    if (min(args.prefix,args.suffix,args.output)<1 or not isinstance(ids,list)
            or len(ids)<end or any(type(t)!=int or t<0 for t in ids[:end])):
        parser.error("supply enough valid token IDs for the requested lengths")
    result = run(args.url.rstrip("/"),ids[:args.prefix],ids[args.prefix:end],
                 args.output,args.timeout,args.model)
    print(json.dumps(result),flush=True)
    return 0 if result["ok"] else 1


if __name__=="__main__":
    raise SystemExit(main())
