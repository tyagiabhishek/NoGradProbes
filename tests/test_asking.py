import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_utils import answer_gap, question_messages, save_selection

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def test_answer_gap_matches_full_logits():
    model = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(TINY)
    prompts = ["one two three four", "a much longer prompt " * 10]
    got = answer_gap(model, tok, prompts, "High", "Low")
    hi, lo = (tok(w, add_special_tokens=False)["input_ids"] for w in ("High", "Low"))
    assert len(hi) == len(lo) == 1
    for g, p in zip(got, prompts):
        with torch.no_grad():
            logits = model(**tok(p, return_tensors="pt")).logits[0, -1]
        assert abs(g - (logits[hi[0]] - logits[lo[0]]).item()) < 1e-3


def test_question_contains_whole_conversation_in_one_message():
    chat = [{"role": "system", "content": "S"}, {"role": "user", "content": "U {x}"}]
    out = question_messages(chat, "Rate this:\n{conversation}\nAnswer:")
    assert len(out) == 1 and "System: S" in out[0]["content"] and "User: U {x}" in out[0]["content"]


def test_save_selection_keeps_other_keys(tmp_path, monkeypatch):
    monkeypatch.setattr("probe_utils.SELECTION", tmp_path / "selection.json")
    save_selection("a", {"layer": 1})
    save_selection("b", {"layer": 2})
    assert json.loads((tmp_path / "selection.json").read_text()) == {"a": {"layer": 1}, "b": {"layer": 2}}
