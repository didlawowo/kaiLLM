import argparse
import logging
from pathlib import Path


def parse(argv=None):
    p = argparse.ArgumentParser(prog="kaillm")
    p.add_argument("command",choices=["serve"])
    p.add_argument("--gguf",type=Path,nargs="+",required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--served-model-name",default="nemochonk-nano")
    p.add_argument("--ctx",type=int,default=131072)
    p.add_argument("--places",type=int,choices=range(1,9),default=4)
    p.add_argument("--kv",choices=["mxfp4"],default="mxfp4")
    p.add_argument("--prefix-cache",action="store_true",
                   help="reuse exact prompt or processed history of idle slots")
    p.add_argument("--linears",choices=["bf16","q8_0"],default="bf16")
    p.add_argument("--no-graph",action="store_true",help="disable decode CUDA graphs")
    p.add_argument("--graph-cache-size",type=int,default=6,metavar="N",
                   help="maximum graph shapes per device for target and separately for draft")
    p.add_argument("--draft-graph",action="store_true",help="capture single-token draft proposals")
    p.add_argument("--no-q8-gemv",action="store_true",help="use the original Q8 tiled kernel")
    p.add_argument("--mtp",type=int,choices=range(4),default=0)
    p.add_argument("--mtp-gguf",type=Path)
    p.add_argument("--tiled-attention",action="store_true",
                   help="experimental 16-head sparse MQA with split KV for small batches")
    p.add_argument("--mixed-prefill-tokens",type=int,default=0,
                   help="total prompt tokens per iteration during decode (0 disables)")
    p.add_argument("--tiled-indexer",action="store_true",
                   help="share DSA keys across aligned prefill rows")
    p.add_argument("--chunk",type=int,default=64)
    p.add_argument("--pipeline-prefill",action="store_true",
                   help="overlap up to four full prompt chunks (MTP off)")
    p.add_argument("--pipeline-streams",action="store_true",
                   help="use separate compute and transfer streams with --pipeline-prefill")
    p.add_argument("--prefill-join-ms",type=int,default=0,
                   help="maximum wait for peers after idle, before the first prompt chunk")
    p.add_argument("--prefill-window",type=int,default=0,metavar="N",
                   help="time the last N prefill chunks and count distinct cold experts")
    p.add_argument("--timing-window",type=int,default=0,metavar="N",
                   help="average CUDA timings over the last N decode steps (0 disables)")
    p.add_argument("--profile-routes",action="store_true",
                   help="collect trunk expert counts per phase and expose /v1/expert-routes")
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--profile",type=Path)
    placement.add_argument("--placement",type=Path,help="training /v1/expert-routes snapshot")
    p.add_argument("--placement-phase",choices=["prefill","decode","all"],default="decode")
    p.add_argument("--hot",type=int,default=512)
    p.add_argument("--reserve-gib",type=float,default=2.5)
    p.add_argument("--host-gib",type=float,default=24)
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8000)
    a = p.parse_args(argv)
    if not 1<=a.graph_cache_size<=32:
        p.error("graph cache size must be in [1,32]")
    if a.mixed_prefill_tokens and not a.places<=a.mixed_prefill_tokens<=2048:
        p.error("mixed prefill budget must be zero or between places and 2048")
    if not 0<=a.prefill_join_ms<=1000:
        p.error("prefill join must be in [0,1000] ms")
    if a.pipeline_streams and (not a.pipeline_prefill or a.mtp):
        p.error("--pipeline-streams requires --pipeline-prefill and --mtp 0")
    if not 0<=a.prefill_window<=4096:
        p.error("prefill window must be in [0,4096]")
    if not 0<=a.timing_window<=4096:
        p.error("timing window must be in [0,4096]")
    if a.ctx%64 or not 64<=a.ctx<=131072 or not 1<=a.chunk<=2048:
        p.error("ctx must be a multiple of 64 in [64,131072], chunk in [1,2048]")
    if bool(a.mtp)!=bool(a.mtp_gguf):
        p.error("provide --mtp-gguf exactly when --mtp is nonzero")
    if not 0<=a.hot<=512 or not 0<=a.host_gib<=256 or not 0<a.reserve_gib<24:
        p.error("invalid placement budget")
    return a


def main():
    args = parse()
    import uvicorn
    from .server import build
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(build(args),host=args.host,port=args.port,workers=1)


if __name__=="__main__":
    main()
