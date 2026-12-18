import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from kvinfer.decode import generate_no_cache
from kvinfer.server import MAX_BODY_BYTES, MAX_PROMPT_CHARS, EngineWorker, create_app

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def served():
    from kvinfer.model import GPT2

    try:
        model = GPT2.from_pretrained("gpt2")
        tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2")
    except OSError:
        pytest.skip("gpt2 weights not available offline")
    app = create_app(model, tok, num_blocks=256, block_size=16, max_batch=4, prefill_chunk=8)
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        yield client, model, tok


class CharTokenizer:
    def __call__(self, text):
        return {"input_ids": [ord(c) % 100 for c in text]}

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


@pytest.fixture
def stalled(tiny):
    """A tiny-model server whose engine never steps, so every request stays queued."""
    app = create_app(tiny, CharTokenizer(), num_blocks=64, block_size=4, max_batch=2, max_queue=2, max_per_client=3)
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        engine, worker = app.state.engine, app.state.worker
        worker.call(lambda: setattr(engine, "step", lambda: time.sleep(0.005))).result(timeout=5)
        yield client, engine, worker
        worker.call(lambda: [engine.cancel(s) for s in [*engine.running, *engine.waiting]]).result(timeout=5)


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def sse_events(response):
    return [line[6:] for line in response.iter_lines() if line.startswith("data: ")]


def test_streaming_generate(served):
    client, model, tok = served
    prompt = "The capital of France is"
    with client.stream("POST", "/generate", json={"prompt": prompt, "max_new_tokens": 12}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = sse_events(r)
    assert events[-1] == "[DONE]"
    *tokens, final = [json.loads(e) for e in events[:-1]]
    expected = generate_no_cache(model, tok(prompt)["input_ids"], 12)
    assert [t["token_id"] for t in tokens] == expected
    assert "".join(t["text"] for t in tokens) == tok.decode(expected)
    assert final["done"] and final["finish_reason"] == "length"
    assert final["usage"]["completion_tokens"] == 12 and final["ttft_ms"] > 0


def test_non_streaming_and_concurrent_requests(served):
    client, model, tok = served
    prompts = ["Once upon a time", "The KV cache", "In 1969, humans", "My favourite food is", "Hello", "GPUs are"]

    def call(prompt):
        r = client.post("/generate", json={"prompt": prompt, "max_new_tokens": 10, "stream": False})
        assert r.status_code == 200
        return r.json()["text"]

    with ThreadPoolExecutor(len(prompts)) as pool:
        texts = list(pool.map(call, prompts))
    assert texts == [tok.decode(generate_no_cache(model, tok(p)["input_ids"], 10)) for p in prompts]


def test_system_prompt_is_prefix_cached(served):
    client, _, tok = served
    system = "You are a helpful assistant that answers questions about distributed systems. " * 3
    body = {"system_prompt": system, "cache_scope": "tenant-a", "max_new_tokens": 4, "stream": False}
    first = client.post("/generate", json={**body, "prompt": "What is Raft?"}).json()
    second = client.post("/generate", json={**body, "prompt": "What is Paxos?"}).json()
    assert first["usage"]["cached_prompt_tokens"] == 0
    assert second["usage"]["cached_prompt_tokens"] == len(tok(system)["input_ids"])
    stats = client.get("/stats").json()
    assert stats["kv"]["prefix_hits"] >= 1 and stats["running"] == 0


def test_prefix_cache_is_not_shared_across_scopes(served):
    client, _, _ = served
    system = "You are a terse assistant that answers questions about operating systems. " * 3
    body = {"system_prompt": system, "prompt": "What is a page table?", "max_new_tokens": 4, "stream": False}
    cached = lambda extra: client.post("/generate", json={**body, **extra}).json()["usage"]["cached_prompt_tokens"]
    before = client.get("/stats").json()["kv"]
    assert cached({"cache_scope": "tenant-a"}) == 0
    assert cached({"cache_scope": "tenant-b"}) == 0
    assert cached({}) == 0
    assert cached({}) == 0
    assert cached({"cache_scope": "tenant-a"}) > 0
    after = client.get("/stats").json()["kv"]
    assert after["prefix_hits"] - before["prefix_hits"] == 1
    assert after["prefix_misses"] - before["prefix_misses"] == 2


def test_stats_is_loopback_only(tiny):
    app = create_app(tiny, CharTokenizer(), num_blocks=64, block_size=4)
    with TestClient(app, base_url="http://localhost", client=("203.0.113.7", 50000)) as remote:
        assert remote.get("/stats").status_code == 403
        assert remote.get("/health").status_code == 200


def test_rejects_oversized_prompt(served):
    client, _, _ = served
    r = client.post("/generate", json={"prompt": "word " * 2000})
    assert r.status_code == 413
    assert client.post("/generate", json={"prompt": ""}).status_code == 422


def test_rejects_oversized_strings_and_bodies(served):
    client, _, _ = served
    too_long = "a" * (MAX_PROMPT_CHARS + 1)
    assert client.post("/generate", json={"prompt": too_long}).status_code == 422
    assert client.post("/generate", json={"prompt": "hi", "system_prompt": too_long}).status_code == 422
    body = b'{"prompt": "' + b"a" * MAX_BODY_BYTES + b'"}'
    r = client.post("/generate", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_worker_survives_a_cancelled_call():
    class Idle:
        has_work = False

    worker = EngineWorker(Idle())
    worker.start()
    try:
        release = threading.Event()
        blocker = worker.call(release.wait)
        ran = []
        cancelled = worker.call(lambda: ran.append(1))
        assert cancelled.cancel()
        release.set()
        assert blocker.result(timeout=5)
        assert worker.call(lambda: "alive").result(timeout=5) == "alive"
        assert ran == [] and worker.is_alive()
    finally:
        worker.stop()


def test_full_queue_returns_429(stalled):
    client, engine, worker = stalled
    queued = [worker.call(lambda: engine.submit([1, 2, 3], 4)).result(timeout=5) for _ in range(2)]
    r = client.post("/generate", json={"prompt": "hello", "stream": False})
    assert r.status_code == 429 and r.headers["retry-after"] == "1"
    worker.call(lambda: engine.cancel(queued[0])).result(timeout=5)
    with ThreadPoolExecutor(1) as pool:
        accepted = pool.submit(client.post, "/generate", json={"prompt": "hello", "stream": False})
        wait_for(lambda: worker.call(lambda: len(engine.waiting)).result(timeout=5) == 2)
        worker.call(lambda: [engine.cancel(s) for s in list(engine.waiting)]).result(timeout=5)
        assert accepted.result(timeout=5).json()["finish_reason"] == "cancelled"


def test_per_client_cap_returns_429(tiny):
    app = create_app(tiny, CharTokenizer(), num_blocks=64, block_size=4, max_queue=8, max_per_client=2)
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        engine, worker = app.state.engine, app.state.worker
        worker.call(lambda: setattr(engine, "step", lambda: time.sleep(0.005))).result(timeout=5)
        body = {"prompt": "hello", "stream": False}
        with ThreadPoolExecutor(2) as pool:
            held = [pool.submit(client.post, "/generate", json=body) for _ in range(2)]
            wait_for(lambda: worker.call(lambda: len(engine.waiting)).result(timeout=5) == 2)
            assert client.post("/generate", json=body).status_code == 429
            worker.call(lambda: [engine.cancel(s) for s in list(engine.waiting)]).result(timeout=5)
            assert [h.result(timeout=5).status_code for h in held] == [200, 200]
        del engine.step
        assert client.post("/generate", json={**body, "max_new_tokens": 2}).status_code == 200


def test_non_streaming_disconnect_cancels_the_sequence(stalled):
    client, engine, worker = stalled
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/generate",
        "raw_path": b"/generate",
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"localhost"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    body = json.dumps({"prompt": "hello", "stream": False}).encode()
    inbound = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return inbound.pop(0) if inbound else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(asyncio.wait_for(client.app(scope, receive, send), timeout=5))
    assert sent[0]["status"] == 499
    wait_for(lambda: worker.call(lambda: not engine.has_work).result(timeout=5))


def test_rejects_unknown_host_header(tiny):
    app = create_app(tiny, CharTokenizer(), num_blocks=64, block_size=4, allowed_hosts=("localhost", "kv.internal"))
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        body = {"prompt": "hello", "max_new_tokens": 2, "stream": False}
        for host in ("attacker.example", "attacker.example:8000", "127.0.0.1"):
            assert client.get("/stats", headers={"host": host}).status_code == 400
            assert client.post("/generate", json=body, headers={"host": host}).status_code == 400
        for host in ("localhost:8000", "kv.internal"):
            assert client.get("/health", headers={"host": host}).status_code == 200
            assert client.post("/generate", json=body, headers={"host": host}).status_code == 200
