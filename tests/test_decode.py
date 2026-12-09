import pytest
import torch

from kvinfer.decode import generate_cached, generate_no_cache, generate_static_batch
from kvinfer.kv_cache import ContiguousKVCache, PagedKVCache
from kvinfer.model import GPT2


def test_cached_decode_matches_no_cache(tiny, prompts):
    for prompt in prompts:
        assert generate_cached(tiny, prompt, 20) == generate_no_cache(tiny, prompt, 20)


def test_static_batch_matches_single(tiny, prompts):
    limits = [20, 3, 11, 1, 7, 15]  # early finishers must not disturb the rest
    expected = [generate_no_cache(tiny, p, n) for p, n in zip(prompts, limits)]
    assert generate_static_batch(tiny, prompts, limits) == expected


@pytest.mark.parametrize("backend", ["contiguous", "paged"])
def test_incremental_logits_match_full_pass(tiny, backend):
    """Feeding tokens in uneven chunks through a cache reproduces the uncached logits."""
    torch.manual_seed(2)
    ids = torch.randint(0, 100, (2, 40))
    full = tiny(ids)
    if backend == "contiguous":
        cache = ContiguousKVCache(tiny.cfg, 2, 40)
    else:
        cache = PagedKVCache(tiny.cfg, num_blocks=32, block_size=4)
    for s in (0, 1):
        cache.admit(s, ids[s].tolist())
    done = 0
    for chunk in (7, 1, 1, 13, 18):
        for s in (0, 1):
            cache.reserve(s, done, done + chunk)
        view = cache.view([0, 1], [done, done], [chunk, chunk])
        out = tiny(ids[:, done : done + chunk], view)
        assert torch.allclose(out, full[:, done : done + chunk], atol=1e-4)
        done += chunk


def test_matches_huggingface_gpt2():
    """The hand-written forward pass computes the same function as the HF model."""
    transformers = pytest.importorskip("transformers")
    try:
        hf = transformers.GPT2LMHeadModel.from_pretrained("gpt2").eval()
        tok = transformers.GPT2TokenizerFast.from_pretrained("gpt2")
    except OSError:
        pytest.skip("gpt2 weights not available offline")
    model = GPT2.from_pretrained("gpt2")
    prompt = tok("The key-value cache stores attention keys and values so that")["input_ids"]
    ids = torch.tensor([prompt])
    with torch.no_grad():
        want = hf(ids).logits
    assert torch.allclose(model(ids), want, atol=2e-3)
    hf_out = hf.generate(ids, max_new_tokens=20, do_sample=False, pad_token_id=50256)[0, len(prompt) :].tolist()
    assert generate_cached(model, prompt, 20) == hf_out
