import json
import threading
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
    with TestClient(app) as client:
        yield client, model, tok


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
    body = {"system_prompt": system, "max_new_tokens": 4, "stream": False}
    first = client.post("/generate", json={**body, "prompt": "What is Raft?"}).json()
    second = client.post("/generate", json={**body, "prompt": "What is Paxos?"}).json()
    assert first["usage"]["cached_prompt_tokens"] == 0
    assert second["usage"]["cached_prompt_tokens"] == len(tok(system)["input_ids"])
    stats = client.get("/stats").json()
    assert stats["kv"]["prefix_hits"] >= 1 and stats["running"] == 0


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
