"""Small OpenAI-compatible text API for the Nano bench."""
import asyncio
import json
import queue
import time
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


def build(args):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from .engine import Engine
    from .worker import Job,Worker
    tokenizer = MistralTokenizer.from_file(str(args.tokenizer))
    tekken = tokenizer.instruct_tokenizer.tokenizer
    engine = Engine(args)
    worker = Worker(engine,tekken.eos_id)

    def encode(body,chat):
        if chat:
            request = ChatCompletionRequest.from_openai(
                messages=body["messages"],reasoning_effort=body.get("reasoning_effort","none"))
            return tokenizer.encode_chat_completion(request).tokens
        prompt = body["prompt"]
        if isinstance(prompt,str):
            return tekken.encode(prompt,bos=True,eos=False)
        if isinstance(prompt,list) and all(type(t) is int and 0<=t<len(engine.embed) for t in prompt):
            return prompt
        raise ValueError("one text prompt or one list of token ids required")

    worker.thread.start()
    return api(args,worker,Job,encode,tokenizer.decode)


def api(args,worker,job_type,encode,decode):
    app = FastAPI()
    name = args.served_model_name

    requests_seen = 0

    def ready():
        if worker.failed.is_set():
            raise HTTPException(503,"inference worker stopped")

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
        try:
            worker.incoming.put_nowait(job)
            requests_seen += 1
        except queue.Full:
            raise HTTPException(429,"queue full")
        base = dict(id=("chatcmpl-" if chat else "cmpl-")+uuid.uuid4().hex,
                    model=name,created=int(time.time()))
        output = []

        def usage():
            info = dict(prompt_tokens=len(tokens),completion_tokens=len(output),
                        total_tokens=len(tokens)+len(output))
            if args.prefix_cache:
                info["prompt_tokens_details"] = {"cached_tokens":job.cached}
            return info

        async def events():
            try:
                while True:
                    try:
                        token,reason = await asyncio.to_thread(job.events.get,True,.25)
                    except queue.Empty:
                        if worker.failed.is_set():
                            raise RuntimeError("inference worker stopped")
                        if await request.is_disconnected():
                            return
                        continue
                    if reason=="error":
                        raise RuntimeError("inference failed, see worker log")
                    output.append(token)
                    yield reason
                    if reason:
                        return
            finally:
                job.cancel.set()

        if not body.get("stream"):
            async for reason in events():
                if reason:
                    text = decode(output)
                    choice = {"message":{"role":"assistant","content":text}} if chat else {"text":text}
                    return dict(**base,object="chat.completion" if chat else "text_completion",
                                choices=[dict(index=0,finish_reason=reason,**choice)],usage=usage())
            raise HTTPException(499,"disconnected")

        async def stream():
            common = dict(**base,object="chat.completion.chunk" if chat else "text_completion")
            def frame(**kwargs):
                return "data: "+json.dumps(dict(**common,**kwargs))+"\n\n"
            sent = ""
            try:
                async for reason in events():
                    text = decode(output)
                    if not reason and text.endswith("\ufffd"):
                        continue
                    delta = text[len(sent):]
                    choice = {"delta":{"content":delta}} if chat else {"text":delta}
                    if chat and not sent:
                        choice["delta"]["role"] = "assistant"
                    sent = text
                    yield frame(choices=[dict(index=0,finish_reason=reason,**choice)])
                if (body.get("stream_options") or {}).get("include_usage"):
                    yield frame(choices=[],usage=usage())
            except RuntimeError as exc:
                yield "data: "+json.dumps({"error":{"message":str(exc)}})+"\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(),media_type="text/event-stream")
    return app
