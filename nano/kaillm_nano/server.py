"""Small OpenAI-compatible text API for the Nano bench."""
import asyncio
import json
import logging
import queue
import time
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST
from .metrics import NanoMetrics
from .chat import Markers, Reply, effort


PING_SECONDS = 15.
LOG = logging.getLogger("nano")


class JobStream(StreamingResponse):
    """Cover disconnects during the initial flush, before events() resumes."""
    def __init__(self,content,job):
        super().__init__(content,media_type="text/event-stream",
                         headers={"Cache-Control":"no-cache, no-transform",
                                  "X-Accel-Buffering":"no"})
        self.job = job

    async def __call__(self,scope,receive,send):
        try:
            await super().__call__(scope,receive,send)
        finally:
            self.job.cancel.set()


def build(args):
    from mistral_common.exceptions import MistralCommonException
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from .engine import Engine
    from .worker import Job,Worker
    tokenizer = MistralTokenizer.from_file(str(args.tokenizer))
    tekken = tokenizer.instruct_tokenizer.tokenizer
    markers = Markers.from_tokenizer(tokenizer)
    engine = Engine(args)
    worker = Worker(engine,tekken.eos_id)

    def encode(body,chat):
        if chat:
            try:
                return markers.encode(tokenizer,ChatCompletionRequest,body)
            except MistralCommonException as exc:
                raise ValueError(str(exc)) from exc
        prompt = body["prompt"]
        if isinstance(prompt,str):
            return tekken.encode(prompt,bos=True,eos=False)
        if isinstance(prompt,list) and all(type(t) is int and 0<=t<len(engine.embed) for t in prompt):
            return prompt
        raise ValueError("one text prompt or one list of token ids required")

    app = api(args,worker,Job,encode,tokenizer.decode,markers)
    worker.thread.start()
    return app


def api(args,worker,job_type,encode,decode,markers=None):
    app = FastAPI()
    name = args.served_model_name

    requests_seen = 0
    metrics = getattr(worker,"metrics",None) or NanoMetrics(worker)

    @app.get("/metrics")
    def scrape():
        return Response(metrics.render(),headers={"Content-Type":CONTENT_TYPE_LATEST})

    def ready():
        if worker.failed.is_set():
            raise HTTPException(503,"inference worker stopped")

    @app.get("/v1/timings")
    def timings():
        ready()
        return worker.engine.timings.report()

    @app.get("/v1/expert-routes")
    def expert_routes():
        ready()
        routes = getattr(worker.engine,"routes",None)
        if routes is None:
            raise HTTPException(409,"enable --profile-routes")
        if worker.active or not worker.incoming.empty():
            raise HTTPException(409,"wait for the benchmark to be idle")
        before = requests_seen
        counts = routes.snapshot()
        if before!=requests_seen or worker.active or not worker.incoming.empty():
            raise HTTPException(409,"concurrent traffic during snapshot")
        return {"run_id":routes.run_id,"requests":before,"counts":counts,"hot":routes.hot}

    @app.get("/health")
    def health():
        ready()
        routes = getattr(worker.engine,"routes",None)
        return {"expert_routes":routes.health() if routes is not None else None,"status":"ok","ctx":args.ctx,"places":args.places,"mtp":args.mtp,
                "kv":args.kv,**worker.engine.stats,**worker.counters}

    @app.get("/v1/models")
    def models():
        return {"object":"list","data":[{"id":name,"object":"model","owned_by":"kaillm",
                                         "created":0,"max_model_len":args.ctx}]}

    @app.post("/v1/completions")
    @app.post("/v1/chat/completions")
    async def generate(request:Request):
        nonlocal requests_seen
        entered = time.monotonic()
        ready()
        chat = "/chat/" in request.url.path
        body = await request.json()
        if not isinstance(body,dict):
            raise HTTPException(400,"expected JSON object")
        if body.get("model",name)!=name:
            raise HTTPException(404,"unknown model")
        if (body.get("n",1)!=1 or body.get("tools") or body.get("stop")
                or body.get("top_p",1)!=1 or body.get("logprobs")):
            raise HTTPException(400,"supports single text generations, full distribution, no stop overrides")
        try:
            no_think = chat and markers is not None and effort(body) is None
            tokens = list(encode(body,chat))
            limit = int(body.get("max_completion_tokens",body.get("max_tokens",256)))
            temp = float(body.get("temperature",0))
            if not tokens or limit<1 or len(tokens)+limit>args.ctx or not 0<=temp<=2:
                raise ValueError(f"prompt={len(tokens)}, output={limit}, context={args.ctx}, T={temp}")
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            raise HTTPException(400,str(exc)) from exc
        salt = body.get("cache_salt","")
        if not isinstance(salt,str) or len(salt)>256:
            raise HTTPException(400,"cache_salt must be a string of at most 256 characters")
        job = job_type(tokens,limit,temp,worker.eos)
        job.salt = salt
        if no_think:
            job.blocked = (markers.begin,markers.end)
        reply = Reply(decode,markers if chat else None,
                      bool(chat and markers and tokens[-1]==markers.begin))
        try:
            job.started = time.monotonic()
            worker.incoming.put_nowait(job)
            requests_seen += 1
        except queue.Full:
            metrics.results.labels("queue_full").inc()
            raise HTTPException(429,"queue full")
        base = dict(id=("chatcmpl-" if chat else "cmpl-")+uuid.uuid4().hex,
                    model=name,created=int(time.time()))
        output = []

        def usage():
            info = dict(prompt_tokens=len(tokens),completion_tokens=len(output),
                        total_tokens=len(tokens)+len(output))
            if chat:
                info["completion_tokens_details"] = {"reasoning_tokens":reply.reasoning_tokens}
            if args.prefix_cache:
                info["prompt_tokens_details"] = {"cached_tokens":job.cached}
            return info

        async def events():
            recorded = False
            try:
                streaming = bool(body.get("stream"))
                if streaming:
                    # Force a body write even if the ASGI server buffers headers.
                    yield None,None
                    next_ping = time.monotonic()+PING_SECONDS
                while True:
                    try:
                        token,reason = await asyncio.to_thread(job.events.get,True,.25)
                    except queue.Empty:
                        if worker.failed.is_set():
                            raise RuntimeError("inference worker stopped")
                        if await request.is_disconnected():
                            return
                        if streaming and not output and time.monotonic()>=next_ping:
                            yield None,None
                            next_ping = time.monotonic()+PING_SECONDS
                        continue
                    if reason=="error":
                        raise RuntimeError("inference failed, see worker log")
                    output.append(token)
                    delta = reply.push(token,reason)
                    if reason:
                        metrics.results.labels(reason).inc()
                        metrics.duration.observe(time.monotonic()-entered)
                        recorded = True
                    yield reason,delta
                    if reason:
                        return
            except Exception:
                metrics.results.labels("error").inc()
                recorded = True
                raise
            finally:
                if not recorded:
                    metrics.results.labels("cancelled").inc()
                job.cancel.set()

        if not body.get("stream"):
            async for reason,_ in events():
                if reason:
                    message = reply.message()
                    choice = {"message":{"role":"assistant",**message}} if chat else {"text":message["content"]}
                    return dict(**base,object="chat.completion" if chat else "text_completion",
                                choices=[dict(index=0,finish_reason=reason,**choice)],usage=usage())
            raise HTTPException(499,"disconnected")

        async def stream():
            common = dict(**base,object="chat.completion.chunk" if chat else "text_completion")
            def frame(**kwargs):
                return "data: "+json.dumps(dict(**common,**kwargs))+"\n\n"
            first = True
            try:
                async for reason,delta in events():
                    if delta is None:
                        yield ": ping\n\n"
                        continue
                    if not reason and not delta:
                        continue
                    if chat and first:
                        delta["role"] = "assistant"
                    first = False
                    choice = {"delta":delta} if chat else {"text":delta.get("content","")}
                    yield frame(choices=[dict(index=0,finish_reason=reason,**choice)])
                if (body.get("stream_options") or {}).get("include_usage"):
                    yield frame(choices=[],usage=usage())
            except Exception:
                LOG.exception("Nano streaming generation failed")
                error = dict(message="Nano inference failed",type="server_error",
                             code="inference_error",param=None)
                yield "event: error\ndata: "+json.dumps({"error":error})+"\n\n"
                return
            yield "data: [DONE]\n\n"

        return JobStream(stream(),job)
    return app
