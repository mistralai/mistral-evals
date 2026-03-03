import pytest

from eval.metrics import (
    ANLS,
    AnywhereInAnswerRelaxedCorrectness,
    ExplicitPromptRelaxedCorrectness,
    RelaxedCorrectness,
    VQAMatch,
)


# ── VQAMatch ──────────────────────────────────────────────────────────────────


class TestVQAMatch:
    metric = VQAMatch()

    def test_name(self):
        assert self.metric.name == "vqa_match"

    def test_exact_match_single(self):
        assert self.metric.score("cat", "cat") == pytest.approx(1 / 3)

    def test_exact_match_three_identical(self):
        assert self.metric.score("cat", ["cat", "cat", "cat"]) == pytest.approx(1.0)

    def test_exact_match_four_identical(self):
        """min(1.0, 4/3) should clamp to 1.0."""
        assert self.metric.score("cat", ["cat", "cat", "cat", "cat"]) == pytest.approx(1.0)

    def test_partial_score_two_matches(self):
        assert self.metric.score("cat", ["cat", "dog", "cat"]) == pytest.approx(2 / 3)

    def test_no_match(self):
        assert self.metric.score("cat", ["dog", "bird"]) == pytest.approx(0.0)

    def test_empty_model_answer(self):
        assert self.metric.score("", ["cat"]) == pytest.approx(0.0)

    def test_empty_reference(self):
        assert self.metric.score("", [""]) == pytest.approx(1 / 3)

    def test_normalize_strips_quotes(self):
        """Quoted strings should be unquoted before comparison."""
        assert self.metric.score("cat", ['"cat"']) == pytest.approx(1 / 3)
        assert self.metric.score('"cat"', ["cat"]) == pytest.approx(1 / 3)

    def test_single_string_reference(self):
        """A single string reference should be wrapped in a list internally."""
        assert self.metric.score("hello", "hello") == pytest.approx(1 / 3)

    def test_case_sensitive(self):
        """VQAMatch uses _normalize_string which does NOT lowercase."""
        assert self.metric.score("Cat", ["cat"]) == pytest.approx(0.0)


# ── ANLS ──────────────────────────────────────────────────────────────────────


class TestANLS:
    metric = ANLS()

    def test_name(self):
        assert self.metric.name == "anls"

    def test_identical_strings(self):
        assert self.metric.score("hello world", "hello world") == pytest.approx(1.0)

    def test_completely_different(self):
        score = self.metric.score("abc", "xyz")
        assert score == pytest.approx(0.0)

    def test_similar_strings(self):
        score = self.metric.score("kitten", "sitting")
        assert 0.0 < score < 1.0

    def test_case_insensitive(self):
        assert self.metric.score("Hello", "hello") == pytest.approx(1.0)

    def test_trailing_punctuation_ignored(self):
        assert self.metric.score("hello.", "hello") == pytest.approx(1.0)

    def test_extra_whitespace_normalized(self):
        assert self.metric.score("hello   world", "hello world") == pytest.approx(1.0)

    def test_empty_strings(self):
        # When both strings are empty, dist=0, length=0, value=0.0, so output = 1 - 0.0 = 1.0
        assert self.metric.score("", "") == pytest.approx(1.0)

    def test_multiple_references_takes_best(self):
        score = self.metric.score("cat", ["cat", "dog"])
        assert score == pytest.approx(1.0)

    def test_single_char_edit(self):
        score = self.metric.score("cat", "bat")
        # edit distance 1, length 3 => 1 - 1/3 ~ 0.667
        assert score == pytest.approx(1.0 - 1.0 / 3.0)


# ── RelaxedCorrectness ───────────────────────────────────────────────────────


class TestRelaxedCorrectness:
    metric = RelaxedCorrectness()

    def test_exact_numeric_match(self):
        assert self.metric.score("42", "42") == pytest.approx(1.0)

    def test_numeric_within_tolerance(self):
        # 5% of 100 = 5. So 104 is within tolerance.
        assert self.metric.score("104", "100") == pytest.approx(1.0)

    def test_numeric_at_boundary(self):
        # 5% of 100 = 5. So 105 is exactly at boundary.
        assert self.metric.score("105", "100") == pytest.approx(1.0)

    def test_numeric_outside_tolerance(self):
        # 106 is 6% away from 100
        assert self.metric.score("106", "100") == pytest.approx(0.0)

    def test_exact_text_match(self):
        assert self.metric.score("yes", "yes") == pytest.approx(1.0)

    def test_text_case_insensitive(self):
        assert self.metric.score("Yes", "yes") == pytest.approx(1.0)

    def test_text_no_match(self):
        assert self.metric.score("yes", "no") == pytest.approx(0.0)

    def test_percentage_values(self):
        assert self.metric.score("50%", "50%") == pytest.approx(1.0)

    def test_percentage_vs_decimal(self):
        # 50% vs 0.5 => _to_decimal makes them comparable
        assert self.metric.score("50%", "0.5") == pytest.approx(1.0)

    def test_multiple_choice_letter(self):
        # Single letter target triggers first-letter comparison
        assert self.metric.score("A) Some explanation", "A") == pytest.approx(1.0)

    def test_multiple_choice_wrong(self):
        assert self.metric.score("B) Some explanation", "A") == pytest.approx(0.0)

    def test_dollar_sign_stripped(self):
        assert self.metric.score("$1000", "1000") == pytest.approx(1.0)

    def test_comma_in_number_stripped(self):
        assert self.metric.score("1,000", "1000") == pytest.approx(1.0)

    def test_multiple_references_takes_best(self):
        assert self.metric.score("42", ["100", "42"]) == pytest.approx(1.0)


# ── ExplicitPromptRelaxedCorrectness ──────────────────────────────────────────


class TestExplicitPromptRelaxedCorrectness:
    metric = ExplicitPromptRelaxedCorrectness()

    def test_name(self):
        assert self.metric.name == "explicit_prompt_relaxed_correctness"

    def test_parses_final_answer(self):
        answer = "Let me think... Final Answer: 42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_parses_answer_keyword(self):
        answer = "The answer: 42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_last_occurrence_used(self):
        answer = "The answer: 10\nActually, the answer: 42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_no_answer_keyword_returns_zero(self):
        answer = "I think the result is 42"
        assert self.metric.score(answer, "42") == pytest.approx(0.0)

    def test_markdown_stripped(self):
        answer = "Final Answer: **42**"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_answer_on_next_line(self):
        answer = "Final Answer:\n42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_empty_model_answer(self):
        assert self.metric.score("", "42") == pytest.approx(0.0)

    def test_numeric_tolerance_applied(self):
        answer = "Final Answer: 104"
        assert self.metric.score(answer, "100") == pytest.approx(1.0)

    def test_numeric_outside_tolerance(self):
        answer = "Final Answer: 200"
        assert self.metric.score(answer, "100") == pytest.approx(0.0)


# ── AnywhereInAnswerRelaxedCorrectness ────────────────────────────────────────


class TestAnywhereInAnswerRelaxedCorrectness:
    metric = AnywhereInAnswerRelaxedCorrectness()

    def test_name(self):
        assert self.metric.name == "anywhere_in_answer_relaxed_correctness"

    def test_prefers_explicit_answer(self):
        answer = "The answer: 42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_fallback_number_in_text(self):
        answer = "The total revenue was 1000 dollars last year."
        assert self.metric.score(answer, "1000") == pytest.approx(1.0)

    def test_fallback_number_with_commas(self):
        answer = "The population is 1,000,000 people."
        assert self.metric.score(answer, "1000000") == pytest.approx(1.0)

    def test_fallback_number_with_percent(self):
        answer = "Growth was 25% this quarter."
        assert self.metric.score(answer, "25") == pytest.approx(1.0)

    def test_fallback_text_with_is_pattern(self):
        # Fallback does c.lower() in model_answer (case-sensitive on model_answer side)
        answer = "the capital is paris and it is beautiful."
        assert self.metric.score(answer, "paris") == pytest.approx(1.0)

    def test_fallback_text_with_period_pattern(self):
        answer = "the answer was clearly paris."
        assert self.metric.score(answer, "paris") == pytest.approx(1.0)

    def test_fallback_text_no_match(self):
        answer = "I have no idea what the answer might be"
        assert self.metric.score(answer, "paris") == pytest.approx(0.0)

    def test_fallback_returns_zero_for_unmatched_number(self):
        answer = "The value is 500."
        assert self.metric.score(answer, "999") == pytest.approx(0.0)

    def test_explicit_answer_takes_priority_over_fallback(self):
        answer = "I see 999 but the answer: 42"
        assert self.metric.score(answer, "42") == pytest.approx(1.0)

    def test_fallback_text_double_newline_pattern(self):
        answer = "some reasoning\n\nparis"
        assert self.metric.score(answer, "paris") == pytest.approx(1.0)
