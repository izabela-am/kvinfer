"""HTTP serving layer: POST /generate with Server-Sent Events streaming.

The engine is not thread-safe and a forward pass blocks, so one worker thread
owns it. HTTP handlers never touch the engine directly: they post closures to
the worker's inbox, and token callbacks hop back onto the event loop.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import logging
import os
import queue
import threading
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .engine import Engine, QueueFull, Sequence
from .kv_cache import PagedKVCache
from .model import GPT2, pick_device

log = logging.getLogger("kvinfer")

MAX_PROMPT_CHARS = 32_768
MAX_BODY_BYTES = 512 * 1024
DISCONNECT_POLL_S = 0.25
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]")


class EngineWorker(threading.Thread):
    """Runs `engine.step()` in a loop, executing inbox closures between steps."""

    def __init__(self, engine: Engine):
        super().__init__(daemon=True, name="engine")
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self._stopping = False

    def call(self, fn) -> Future:
        """Run `fn()` on the engine thread; the Future carries its result or exception."""
        fut: Future = Future()
        self.inbox.put((fn, fut))
        return fut

    def stop(self) -> None:
        self.call(lambda: setattr(self, "_stopping", True))
        self.join()

    def run(self) -> None:
        while not self._stopping:
            try:
                self._drain(block=not self.engine.has_work)
            except Exception:
                log.exception("inbox item failed")
                continue
            if self._stopping or not self.engine.has_work:
                continue
            try:
                self.engine.step()
            except Exception:
                log.exception("engine step failed; cancelling in-flight requests")
                for seq in [*self.engine.running, *self.engine.waiting]:
                    self.engine.cancel(seq, reason="error")

    def _drain(self, block: bool) -> None:
        while True:
            try:
                fn, fut = self.inbox.get(block=block)
            except queue.Empty:
                return
            block = False
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                result = fn()
            except Exception as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(result)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    system_prompt: str | None = Field(None, max_length=MAX_PROMPT_CHARS)
    cache_scope: str | None = Field(None, min_length=1, max_length=256)
    max_new_tokens: int = Field(64, ge=1, le=1024)
    stream: bool = True


def _sse(payload) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


def _is_loopback(request: Request) -> bool:
    try:
        return ipaddress.ip_address(request.client.host).is_loopback
    except (AttributeError, ValueError):
        return False


def _summary(seq: Sequence) -> dict:
    return {
        "finish_reason": seq.finish_reason,
        "usage": {
            "prompt_tokens": seq.prompt_len,
            "completion_tokens": len(seq.output),
            "cached_prompt_tokens": seq.prefix_hit_tokens,
        },
        "ttft_ms": round((seq.t_first_token - seq.t_submit) * 1000, 2) if seq.t_first_token else None,
        "total_ms": round((seq.t_finish - seq.t_submit) * 1000, 2),
    }


def create_app(
    model: GPT2 | None = None,
    tokenizer=None,
    *,
    device: str | None = None,
    num_blocks: int = 1024,
    block_size: int = 16,
    max_batch: int = 16,
    prefill_chunk: int | None = 128,
    max_queue: int | None = 64,
    max_per_client: int | None = 8,
    allowed_hosts: tuple[str, ...] = LOOPBACK_HOSTS,
) -> FastAPI:
    """
    allowed_hosts:  Host header values the server answers; others get 400. This
                    stops a web page from reaching a loopback server by DNS rebinding.
    max_queue:      most requests waiting for a batch slot; further ones get 429.
    max_per_client: most unfinished requests per client address; further ones get 429.
    """
    state: dict = {}
    active: Counter[str] = Counter()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from transformers import GPT2TokenizerFast

        m = model or GPT2.from_pretrained("gpt2", device=pick_device(device))
        state["tok"] = tokenizer or GPT2TokenizerFast.from_pretrained("gpt2")
        kv = PagedKVCache(m.cfg, num_blocks=num_blocks, block_size=block_size, device=m.device)
        state["engine"] = Engine(m, kv, max_batch=max_batch, prefill_chunk=prefill_chunk, max_waiting=max_queue)
        state["worker"] = EngineWorker(state["engine"])
        app.state.engine, app.state.worker = state["engine"], state["worker"]
        state["worker"].start()
        state["tokenize"] = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenize")
        log.info("serving on %s: %d blocks x %d tokens, max_batch=%d", m.device, num_blocks, block_size, max_batch)
        yield
        state["tokenize"].shutdown()
        state["worker"].stop()

    app = FastAPI(title="kvinfer", lifespan=lifespan, max_body_size=MAX_BODY_BYTES)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts), www_redirect=False)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats(request: Request):
        if not _is_loopback(request):
            raise HTTPException(status_code=403, detail="/stats is only served to loopback clients")
        engine: Engine = state["engine"]
        snapshot = lambda: {
            "running": len(engine.running),
            "waiting": len(engine.waiting),
            "steps": engine.steps,
            "kv": engine.kv.stats(),
        }
        return await asyncio.wrap_future(state["worker"].call(snapshot))

    @app.post("/generate")
    async def generate(req: GenerateRequest, request: Request):
        tok, engine, worker = state["tok"], state["engine"], state["worker"]
        loop = asyncio.get_running_loop()

        client = request.client.host if request.client else ""
        if max_per_client and active[client] >= max_per_client:
            raise HTTPException(429, f"client already has {max_per_client} requests in flight", {"Retry-After": "1"})
        active[client] += 1
        released = False

        def release():
            nonlocal released
            if not released:
                released = True
                active[client] -= 1
                if not active[client]:
                    del active[client]

        def encode():
            system_ids = tok(req.system_prompt)["input_ids"] if req.system_prompt else []
            return system_ids, system_ids + tok(req.prompt)["input_ids"]

        events: asyncio.Queue = asyncio.Queue()

        def on_token(seq, token):
            loop.call_soon_threadsafe(events.put_nowait, token)

        def finished():
            release()
            events.put_nowait(None)

        def on_finish(seq):
            loop.call_soon_threadsafe(finished)

        try:
            system_ids, prompt_ids = await loop.run_in_executor(state["tokenize"], encode)
            submit = lambda: engine.submit(
                prompt_ids,
                req.max_new_tokens,
                prefix_len=len(system_ids) if req.cache_scope else 0,
                prefix_scope=req.cache_scope or "",
                on_token=on_token,
                on_finish=on_finish,
            )
            seq: Sequence = await asyncio.wrap_future(worker.call(submit))
        except BaseException as exc:
            release()
            if isinstance(exc, QueueFull):
                raise HTTPException(429, str(exc), {"Retry-After": "1"}) from exc
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            raise

        async def text_deltas():
            """Yield (text, token_id) as tokens arrive, never splitting a UTF-8 character."""
            ids, sent = [], 0
            while (token := await events.get()) is not None:
                ids.append(token)
                text = tok.decode(ids)
                if text.endswith("�"):
                    continue
                yield text[sent:], token
                sent = len(text)

        async def collect():
            return "".join([delta async for delta, _ in text_deltas()])

        if not req.stream:
            pending = asyncio.ensure_future(collect())
            try:
                while not (await asyncio.wait({pending}, timeout=DISCONNECT_POLL_S))[0]:
                    if await request.is_disconnected():
                        return Response(status_code=499)
                return {"text": pending.result(), **_summary(seq)}
            finally:
                pending.cancel()
                if not seq.finished:
                    worker.call(lambda: engine.cancel(seq))

        async def stream():
            try:
                async for delta, token in text_deltas():
                    yield _sse({"text": delta, "token_id": token})
                yield _sse({"done": True, **_summary(seq)})
                yield _sse("[DONE]")
            finally:
                if not seq.finished:
                    worker.call(lambda: engine.cancel(seq))

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    return app


def main() -> None:
    import uvicorn

    env = os.environ.get
    p = argparse.ArgumentParser(description="Serve GPT-2 with continuous batching and a paged KV cache.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="NAME",
        help="extra Host header value to accept, e.g. the name clients use for a non-loopback --host; repeatable",
    )
    p.add_argument("--device", default=env("KVINFER_DEVICE"), help="cuda | mps | cpu (default: best available)")
    p.add_argument("--num-blocks", type=int, default=1024, help="KV pool size in blocks")
    p.add_argument("--block-size", type=int, default=16, help="tokens per KV block")
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--prefill-chunk", type=int, default=128, help="prompt tokens per sequence per step; 0 = unchunked")
    p.add_argument("--max-queue", type=int, default=64, help="requests waiting for a batch slot; 0 = unbounded")
    p.add_argument("--max-per-client", type=int, default=8, help="unfinished requests per client address; 0 = unbounded")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    bound = [] if a.host in ("0.0.0.0", "::") else [f"[{a.host}]" if ":" in a.host else a.host]
    app = create_app(
        device=a.device,
        num_blocks=a.num_blocks,
        block_size=a.block_size,
        max_batch=a.max_batch,
        prefill_chunk=a.prefill_chunk or None,
        max_queue=a.max_queue or None,
        max_per_client=a.max_per_client or None,
        allowed_hosts=tuple(dict.fromkeys([*LOOPBACK_HOSTS, *bound, *a.allowed_host])),
    )
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
