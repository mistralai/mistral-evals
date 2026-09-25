"""Regression tests for the single-letter (multiple choice) branch of
RelaxedCorrectness._relaxed_correctness, exercised through score() of the
three metric classes: a reply that only starts with the option letter (for
example "Blue" for option B) must not be credited."""

import pytest

from eval.metrics import (
    AnywhereInAnswerRelaxedCorrectness,
    ExplicitPromptRelaxedCorrectness,
    RelaxedCorrectness,
)

explicit = ExplicitPromptRelaxedCorrectness()
anywhere = AnywhereInAnswerRelaxedCorrectness()
plain = RelaxedCorrectness()

# ---- bug cases: a word that merely starts with the option letter must not score
BUG = [
    ("Final Answer: Blue", "B"),  # wrong option text (answer was Black)
    ("Final Answer: **Blue**", "B"),  # markdown is stripped first
    ("Final Answer: blue", "B"),
    ("Final Answer: Cannot be determined from the image", "C"),  # refusal
    ("Final Answer: Both", "B"),
    ("Final Answer: All of the above", "A"),
    ("Final Answer: Neither", "N"),
    ("Analysis...\nFinal Answer: Blue\n", "B"),
]


@pytest.mark.parametrize("reply,target", BUG)
def test_bug_explicit_string_target(reply, target):
    assert explicit.score(reply, target) == 0.0


@pytest.mark.parametrize("reply,target", BUG)
def test_bug_explicit_list_target(reply, target):
    # MMMU passes the reference as a list, e.g. ["B"]
    assert explicit.score(reply, [target]) == 0.0


@pytest.mark.parametrize("reply,target", BUG)
def test_bug_anywhere(reply, target):
    assert anywhere.score(reply, target) == 0.0


@pytest.mark.parametrize(
    "prediction,target", [("Blue", "B"), ("Cannot", "C"), ("blue", "B"), ("Both", "B")]
)
def test_bug_base_class(prediction, target):
    assert plain.score(prediction, target) == 0.0


# ---- controls and correct inputs: must score 1.0 before and after
GOOD = [
    ("Final Answer: D", "D"),
    ("Final Answer: b", "B"),  # case-insensitive
    ("Final Answer: (B)", "B"),
    ("Final Answer: **B**", "B"),
    ("Final Answer: B.", "B"),
    ("Final Answer: B:", "B"),
    ("Final Answer: B. Black", "B"),
    ("Final Answer: B: Black", "B"),
    # CORRECT inputs a naive fix can break: the parser strips ( and ) first, so
    # these reach the branch as "B Black" (letter, space, option text).
    ("Final Answer: B) Black", "B"),
    ("Final Answer: (B) Black", "B"),
    ("Final Answer: (B) because the graph rises", "B"),
    ("Final Answer:\nB", "B"),
    ("Final Answer: E", "E"),
    ("Final Answer: I", "I"),  # MMMU goes up to option I
]


@pytest.mark.parametrize("reply,target", GOOD)
@pytest.mark.parametrize("wrap", [str, lambda t: [t]])
def test_good_explicit(reply, target, wrap):
    assert explicit.score(reply, wrap(target)) == 1.0
    assert anywhere.score(reply, wrap(target)) == 1.0


def test_good_list_target_any_of():
    assert explicit.score("Final Answer: B", ["A", "B"]) == 1.0


@pytest.mark.parametrize(
    "prediction,target", [("B", "B"), ("b", "B"), ("B. Black", "B")]
)
def test_good_base_class(prediction, target):
    assert plain.score(prediction, target) == 1.0


# ---- controls that must be 0.0 before and after
@pytest.mark.parametrize(
    "reply,target",
    [
        ("Final Answer: C", "D"),
        ("Final Answer: Green", "B"),
        ("Final Answer: (A)", "B"),
        ("Final Answer: A. Some explanation", "B"),
        ("no final marker here, B", "B"),
        ("", "B"),
    ],
)
def test_wrong_stays_wrong(reply, target):
    assert explicit.score(reply, target) == 0.0


# ---- other branches are untouched
@pytest.mark.parametrize(
    "reply,target,expected",
    [
        ("Final Answer: 42", "42", 1.0),
        ("Final Answer: 104", "100", 1.0),
        ("Final Answer: 200", "100", 0.0),
        ("Final Answer: 50%", "0.5", 1.0),
        ("Final Answer: Paris", "Paris", 1.0),
        ("Final Answer: Blue", "Blue", 1.0),  # multi-letter target: text compare
        ("Final Answer: Blue", "Black", 0.0),
        ("Final Answer: yes", "Yes", 1.0),
    ],
)
def test_other_branches(reply, target, expected):
    assert explicit.score(reply, target) == expected
    assert anywhere.score(reply, target) == expected


def test_anywhere_fallback_unchanged():
    # No "answer:" marker: falls back to searching the raw text.
    assert anywhere.score("so the correct option is b.", "B") == 1.0
