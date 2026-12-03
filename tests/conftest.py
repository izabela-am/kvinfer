import pytest
import torch

from kvinfer.model import GPT2, GPT2Config


@pytest.fixture(scope="session")
def tiny():
    """Random-weight 2-layer model: fast, no download, still exercises every code path."""
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=101, n_positions=128, n_embd=32, n_layer=2, n_head=4, eos_token_id=100)
    model = GPT2(cfg).eval()
    # Default init gives near-uniform logits; widen them so greedy argmax is never a near-tie.
    with torch.no_grad():
        model.wte.weight.normal_(0, 1.0)
    return model


@pytest.fixture
def prompts():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(0, 100, (n,), generator=g).tolist() for n in (5, 17, 1, 33, 9, 16)]
