"""Regression test for the ANLS score-thresholding bug.

`ANLS.score()` hardcoded its threshold to 0.0, making the threshold check
permanently dead -- every answer got partial credit proportional to edit
distance, no matter how unrelated it was to the reference. Per the original
ANLS definition (Biten et al., ICCV 2019), answers below the similarity
threshold should score 0, not partial credit.
"""

from eval.metrics import ANLS


def test_near_total_mismatch_scores_zero():
    metric = ANLS()
    score = metric.score("completely unrelated text here", "x")
    assert score == 0.0


def test_exact_match_scores_one():
    metric = ANLS()
    assert metric.score("hello world", "hello world") == 1.0


def test_near_miss_above_threshold_keeps_partial_credit():
    # Levenshtein("kitten", "sitting") = 3, length 7 -> similarity ~0.571,
    # above tau=0.5, so this must NOT be zeroed out by the threshold fix.
    metric = ANLS()
    score = metric.score("kitten", "sitting")
    assert 0.0 < score < 1.0


def test_minor_typo_keeps_high_partial_credit():
    # ANLS exists specifically to tolerate small OCR-level errors like this.
    metric = ANLS()
    score = metric.score("helllo world", "hello world")
    assert score > 0.5
