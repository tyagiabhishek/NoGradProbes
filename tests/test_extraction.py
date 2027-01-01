import copy

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_utils import extract, extract_tokens, format_prompt, load_activations, save_activations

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


def test_token_rows_average_to_the_saved_mean(tiny):
    prompts = ["short prompt", "a much longer prompt " * 20, "medium length prompt here"]
    want = extract(*tiny, prompts)["mean"]
    for layer in (0, 1):
        tokens, offsets = extract_tokens(*tiny, prompts, layer, max_batch_tokens=40)
        assert tokens.dtype == np.float16 and len(offsets) == 4 and offsets[-1] == len(tokens)
        for i in range(3):
            rows = tokens[offsets[i]:offsets[i + 1]].astype("float32")
            np.testing.assert_allclose(rows.mean(0), want[i, layer], atol=1e-2)


def test_extract_tokens_stops_after_its_layer_and_cleans_up(tiny):
    layers, ran = tiny[0].model.layers, []
    spy = layers[1].register_forward_pre_hook(lambda *a: ran.append(1))
    before = [len(layer._forward_hooks) for layer in layers]
    try:
        extract_tokens(*tiny, ["hello there"], 0)
    finally:
        spy.remove()
    assert ran == [] and [len(layer._forward_hooks) for layer in layers] == before


def test_extract_tokens_can_write_straight_to_disk(tiny, tmp_path):
    prompts = ["hello there", "one two three four"]
    want, _ = extract_tokens(*tiny, prompts, 0)
    extract_tokens(*tiny, prompts, 0, path=tmp_path / "x.npy")
    np.testing.assert_array_equal(np.load(tmp_path / "x.npy"), want)
