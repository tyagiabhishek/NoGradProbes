import json

import numpy as np

from probe_utils import (
    DEV_SPLITS, SPLITS, best_cutoff, bootstrap_auroc, drop_final_reply, grouped_split, to_messages,
    tpr_at_fpr,
)


def test_plain_text_starting_with_bracket_stays_one_message():
    assert to_messages("[urgent] help") == [{"role": "user", "content": "[urgent] help"}]
    assert to_messages("[1, 2]") == [{"role": "user", "content": "[1, 2]"}]


def test_json_conversation_is_parsed():
    m = [{"role": "system", "content": "a"}, {"role": "user", "content": "b"}]
    assert to_messages(json.dumps(m)) == m


def test_grouped_split_keeps_pairs_together():
    ids = [f"p{i // 3}" for i in range(300)]
    tr, va = grouped_split(ids)
    assert not {ids[i] for i in tr} & {ids[i] for i in va}
    assert sorted([*tr, *va]) == list(range(300)) and 30 <= len(va) <= 60


def test_tpr_never_exceeds_fpr_budget():
    assert tpr_at_fpr([0, 0, 1, 1], [.1, .2, .8, .9]) == 1.0
    assert tpr_at_fpr([0, 0, 1, 1], [.5, .5, .5, .5]) == 0.0
    assert tpr_at_fpr([0, 0, 1, 1], [.1, .85, .8, .9]) == 0.5


def test_paired_bootstrap_of_identical_scores_is_zero():
    y, s = [0, 1] * 50, list(range(100))
    assert bootstrap_auroc(y, s, other=s) == (0.0, 0.0, 0.0)


def test_bootstrap_interval_contains_estimate():
    y, s = [0, 1] * 50, [i % 7 for i in range(100)]
    est, lo, hi = bootstrap_auroc(y, s, n=200)
    assert lo < est < hi


def test_final_reply_is_dropped_but_earlier_replies_stay():
    u, a = {"role": "user", "content": "q"}, {"role": "assistant", "content": "r"}
    assert drop_final_reply([u, a, u, a]) == [u, a, u]
    assert drop_final_reply([u, a, u]) == [u, a, u]


def test_best_cutoff_separates_shifted_scores():
    y, s = np.array([0, 0, 1, 1]), np.array([-9.0, -8.0, -4.0, -3.0])
    cut = best_cutoff(y, s)
    assert -8 <= cut < -4 and ((s > cut) == y).all()


def test_dev_splits_never_overlap_test_splits():
    assert not set(DEV_SPLITS.values()) & set(SPLITS.values())
    assert all(split == "validation" for _, split in DEV_SPLITS.values())


def test_every_split_the_notebooks_load_is_extracted_by_notebook_1():
    import json
    from pathlib import Path
    cells = json.loads(Path("01_data_and_activations.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    saving = next(c for c in code if "save_activations(name" in c)
    assert "DEV_SPLITS" in saving
