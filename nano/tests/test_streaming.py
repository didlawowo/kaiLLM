"""Drive ASGI directly: a buffered TestClient cannot prove early delivery."""
import asyncio
import json
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from kaillm_nano.cli import parse
from kaillm_nano.server import api


class EarlyStream(unittest.IsolatedAsyncioTestCase):
    async def drive(self,path,fail=False):
        args = parse(["serve","--gguf","m","--tokenizer","t"])
        incoming = queue.Queue()
        worker = SimpleNamespace(incoming=incoming,failed=threading.Event(),eos=0)
        app = api(args,worker,lambda *a:SimpleNamespace(events=queue.Queue(),cancel=threading.Event()),
                  lambda *_:[1],lambda _:"42")
        scope = dict(type="http",asgi={"spec_version":"2.4"},http_version="1.1",
                     method="POST",scheme="http",path=path,query_string=b"",headers=[])
        body = json.dumps(dict(stream=True,prompt="x",messages=[])).encode()
        input_queue = asyncio.Queue()
        input_queue.put_nowait(dict(type="http.request",body=body))
        output = asyncio.Queue()
        with patch("kaillm_nano.server.PING_SECONDS",.01):
            task = asyncio.create_task(app(scope,input_queue.get,output.put))
            try:
                head = await asyncio.wait_for(output.get(),2)
                self.assertEqual(head["status"],200)
                self.assertEqual(dict(head["headers"])[b"x-accel-buffering"],b"no")
                job = incoming.get_nowait()
                for _ in range(2):
                    frame = await asyncio.wait_for(output.get(),2)
                    self.assertTrue(frame["more_body"])
                    self.assertEqual(frame["body"],b": ping\n\n")
                # The worker is deliberately silent until both pings arrive.
                job.events.put((None,"error") if fail else (3,"length"))
                await asyncio.wait_for(task,2)
                self.assertTrue(job.cancel.is_set())
                data = b"".join(output.get_nowait()["body"] for _ in range(output.qsize()))
                if fail:
                    self.assertTrue(data.startswith(b"event: error\ndata: "))
                    self.assertEqual(json.loads(data.splitlines()[1][6:])["error"]["type"],"server_error")
                    self.assertNotIn(b"[DONE]",data)
                else:
                    self.assertIn(b"42",data)
                    self.assertTrue(data.endswith(b"data: [DONE]\n\n"))
            finally:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)

    async def test_admission_before_generation(self):
        await self.drive("/v1/completions")
        await self.drive("/v1/chat/completions")

    async def test_late_failure(self):
        with self.assertLogs("nano",level="ERROR"):
            await self.drive("/v1/completions",True)
