import base64
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from eval.tasks.mm_mt_bench import Judgement, MultimodalLLMJudge, MultimodalMTBench


class JudgePromptTests(unittest.TestCase):
    def test_replays_real_turn_content_and_image_in_order(self):
        image = Image.new("RGB", (3, 2), "blue")
        messages = [
            {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": "What color?"}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "Blue."}]},
            {"role": "user", "content": "How wide?"},
            {"role": "assistant", "content": [{"type": "text", "text": "Three."}]},
        ]
        row = {"image": image, "conversation": json.dumps(messages), "category": "test"}
        task = MultimodalMTBench()
        with patch("eval.tasks.mm_mt_bench.load_dataset", return_value={"eval": [row]}):
            task.load_eval()
        interaction = task.interactions[-1]
        interaction.model_answer = "3 pixels"
        with patch("eval.tasks.mm_mt_bench.openai.OpenAI"):
            judge = MultimodalLLMJudge("test")
        with patch.object(judge, "_query_judge", return_value=Judgement("ok", 8)) as query:
            judge.get_judgement(interaction)

        prompt = query.call_args.args[0]
        self.assertEqual([c["type"] for c in prompt], ["text", "image_url", "text"])
        url = prompt[1]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as decoded:
            self.assertEqual(decoded.tobytes(), image.tobytes())
        self.assertIn("What color?\n\n### Reference answer:\nBlue.", prompt[2]["text"])
        self.assertIn("How wide?\n\n### Reference answer:\nThree.", prompt[2]["text"])
        self.assertIn("### Assistant's answer:\n3 pixels", prompt[2]["text"])
        self.assertIs(interaction.request["messages"][0]["content"][0]["image"], image)
