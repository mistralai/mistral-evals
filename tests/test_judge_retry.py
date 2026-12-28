import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

from eval.tasks.mm_mt_bench import MultimodalLLMJudge


def reply(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class JudgeRetryTests(unittest.TestCase):
    def setUp(self):
        with patch("eval.tasks.mm_mt_bench.openai.OpenAI"):
            self.judge = MultimodalLLMJudge("test")
        self.create = self.judge.client.chat.completions.create

    @patch("eval.tasks.mm_mt_bench.time.sleep")
    def test_missing_rating_exhausts_retry_budget(self, sleep):
        # A finite list also keeps this test bounded if the retry loop regresses.
        self.create.side_effect = [reply("Cannot evaluate.")] * self.judge.API_MAX_RETRY
        with self.assertRaisesRegex(ValueError, "rating"):
            self.judge._query_judge([])
        self.assertEqual(self.create.call_count, self.judge.API_MAX_RETRY)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])

    @patch("eval.tasks.mm_mt_bench.time.sleep")
    def test_mixed_failures_recover_on_last_attempt(self, sleep):
        self.create.side_effect = [TimeoutError(), reply("No score"), reply("Rating: [[7.5]]")]
        result = self.judge._query_judge([])
        self.assertEqual(result.grade, 7.5)
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])
