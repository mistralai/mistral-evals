from eval.metrics import Metric
from eval.models import Model
from eval.task import Eval, Interaction


class _StubEval(Eval):
    """Minimal Eval subclass so we can exercise get_responses() directly."""

    @property
    def metric_fns(self) -> list[Metric]:
        return []

    def _to_interaction(self, row):
        raise NotImplementedError

    def load_eval(self):
        raise NotImplementedError


class _FlakyModel(Model):
    """Fails for one specific request id, mimicking VLLMModel after exhausted retries."""

    def __init__(self, fail_id: int):
        self.fail_id = fail_id

    def __call__(self, request):
        if request["id"] == self.fail_id:
            raise RuntimeError("Failed to get a response.")
        return f"answer-{request['id']}"


def test_get_responses_preserves_successful_interactions_when_one_fails():
    eval_ = _StubEval()
    eval_.interactions = [Interaction(request={"id": i}, reference_answer="x") for i in range(5)]

    # Before the fix, this raised and eval_.interactions was left unchanged
    # (still un-answered), discarding every successfully-computed response.
    eval_.get_responses(_FlakyModel(fail_id=2))

    assert len(eval_.interactions) == 4
    answered_ids = sorted(i.request["id"] for i in eval_.interactions)
    assert answered_ids == [0, 1, 3, 4]
    for interaction in eval_.interactions:
        assert interaction.model_answer == f"answer-{interaction.request['id']}"


def test_get_responses_all_succeed():
    eval_ = _StubEval()
    eval_.interactions = [Interaction(request={"id": i}, reference_answer="x") for i in range(3)]

    eval_.get_responses(_FlakyModel(fail_id=-1))

    assert len(eval_.interactions) == 3
    for interaction in eval_.interactions:
        assert interaction.model_answer == f"answer-{interaction.request['id']}"
