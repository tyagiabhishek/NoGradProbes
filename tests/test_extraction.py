import copy

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_utils import extract, format_prompt, load_activations, save_activations

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


@pytest.fixture(scope="module")
def tiny():
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    return model, AutoTokenizer.from_pretrained(TINY)


def test_batched_matches_one_at_a_time(tiny):
    prompts = ["short prompt", "a much longer prompt " * 20, "medium length prompt here"]
    together = extract(*tiny, prompts)
    for i, p in enumerate(prompts):
        alone = extract(*tiny, [p])
        for pos in ("last", "mean"):
            np.testing.assert_allclose(together[pos][i], alone[pos][0], atol=1e-2)


def test_order_survives_when_prompts_span_several_batches(tiny):
    prompts = [f"{i} " * n for i, n in enumerate([30, 3, 25, 4, 18, 2])]
    np.testing.assert_allclose(
        extract(*tiny, prompts, max_batch_tokens=40)["last"],
        extract(*tiny, prompts, max_batch_tokens=10_000)["last"],
        atol=1e-2,
    )


def test_pooling_matches_hidden_states(tiny):
    model, tok = tiny
    ids = tok("hello there my friend", return_tensors="pt")
    with torch.no_grad():
        want = model.model(**ids, output_hidden_states=True).hidden_states[1][0]
    got = extract(model, tok, ["hello there my friend"])
    np.testing.assert_allclose(got["last"][0, 0], want[-1], atol=1e-2)
    np.testing.assert_allclose(got["mean"][0, 0], want[1:].mean(0), atol=1e-2)


def test_mean_of_a_one_token_prompt_is_refused(tiny):
    with pytest.raises(ValueError):
        extract(*tiny, ["a"])


def test_non_finite_activations_raise_and_hooks_are_removed(tiny):
    model = copy.deepcopy(tiny[0])
    with torch.no_grad():
        model.model.layers[0].mlp.down_proj.weight[0, 0] = float("nan")
    # transformers may install hooks of its own, so compare counts instead of expecting zero
    count = lambda: [len(layer._forward_hooks) for layer in model.model.layers]
    before = count()
    with pytest.raises(FloatingPointError):
        extract(model, tiny[1], ["hello there"])
    assert count() == before


def test_format_prompt_ends_where_the_reply_would_start(tiny):
    text = format_prompt(tiny[1], [{"role": "user", "content": "hi"}])
    assert text.endswith("<|im_start|>assistant\n") and "hi" in text


def test_saved_activations_load_back_by_layer(tmp_path, monkeypatch):
    monkeypatch.setattr("probe_utils.ACTIVATIONS", tmp_path)
    acts = {p: np.random.rand(3, 2, 4).astype("float16") for p in ("last", "mean")}
    save_activations("demo", acts, np.array([0, 1, 1]))
    X, y = load_activations("demo", "mean", 1)
    assert X.dtype == np.float32 and y.tolist() == [0, 1, 1]
    np.testing.assert_array_equal(X, acts["mean"][:, 1].astype("float32"))
