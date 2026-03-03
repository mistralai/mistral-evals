from typing import Any, Optional

import copy
import dataclasses
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from eval.metrics import Metric
from eval.models import Model


class LazyImage:
    """A lazy proxy for a PIL image that loads from a HuggingFace dataset on demand.

    This avoids keeping all decoded PIL images in memory at once.
    The image is loaded from the dataset row only when accessed (e.g. via .save() or .format).
    """

    def __init__(self, dataset, index: int, column: str = "image"):
        self._dataset = dataset
        self._index = index
        self._column = column
        self._image = None

    def _load(self):
        if self._image is None:
            self._image = self._dataset[self._index][self._column]
        return self._image

    @property
    def format(self):
        return self._load().format

    def save(self, *args, **kwargs):
        return self._load().save(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._load(), name)


@dataclasses.dataclass
class Interaction:
    """A single round of interaction from a model given a chat completion request."""

    # vLLM compatible chat completion request
    request: dict[str, Any]

    # Reference answer(s).
    reference_answer: str | list[str]

    # Generated answer from model.
    model_answer: Optional[str] = None

    # Computed metrics (filled in after model answers are generated).
    metrics: dict[str, float] = dataclasses.field(default_factory=dict)

    # Extra metadata from dataset (e.g. category).
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)


class Eval(ABC):
    """Base class for an eval task."""

    def __init__(self):
        self.interactions: list[Interaction] = []

    @property
    def metric_fns(self) -> list[Metric]:
        """A list of metrics to compute for request-response pairs."""
        raise NotImplementedError

    @abstractmethod
    def _to_interaction(self, row: Any):
        """Converts a row from eval dataset into Interaction object."""
        raise NotImplementedError

    @abstractmethod
    def load_eval(self):
        """Loads dataset and applies transforms to get chat completion requests."""
        raise NotImplementedError

    def get_responses(self, model: Model):
        """Queries model to get responses for each interaction."""

        futures: dict[Future, Interaction] = {}
        with ThreadPoolExecutor(max_workers=8) as executor:
            for interaction in self.interactions:
                request = copy.copy(interaction.request)
                futures[executor.submit(model, request)] = interaction

            interactions_w_model_ans = []
            for future in tqdm(
                as_completed(futures),
                total=len(self.interactions),
                desc="Querying model",
            ):
                interaction = futures[future]
                interaction.model_answer = future.result()
                interactions_w_model_ans.append(interaction)
            self.interactions = interactions_w_model_ans

    def compute_metrics(self):
        """Computes metrics for each interaction."""
        for interaction in tqdm(self.interactions):
            for metric in self.metric_fns:
                interaction.metrics[metric.name] = metric.score(
                    interaction.model_answer, interaction.reference_answer
                )

    def aggregate_metrics(self) -> dict[str, float]:
        """Aggregates metrics across all the interactions."""
        overall_metrics: dict[str, float] = {}
        for metric in self.metric_fns:
            overall_metrics[metric.name] = np.mean(
                [interaction.metrics[metric.name] for interaction in self.interactions]
            )  # type: ignore
        return overall_metrics

    def save_question_answer(self) -> dict[str, dict[str, str] | str | list[str]]:
        """Save question and answer to a json file."""

        result: dict[str, dict[str, str] | str | list[str]] = {}
        for i in range(len(self.interactions)):
            result[str(i)] = {"request": self.interactions[i].request,
                              "model_answer": self.interactions[i].model_answer,
                              "reference_answer": self.interactions[i].reference_answer}

        return result

class HuggingFaceEval(Eval):
    """Evals hosted on hugging face for which datasets.load_dataset can be used."""

    dataset_name: str
    dataset_split: str

    def get_dataset(self):
        return load_dataset(self.dataset_name)[self.dataset_split]

    @staticmethod
    def _image_columns(dataset) -> list[str]:
        """Return column names that contain PIL images."""
        from datasets import Image as HFImage

        return [
            col
            for col, feat in dataset.features.items()
            if isinstance(feat, HFImage)
        ]

    def load_eval(self):
        """Loads dataset and applies transforms to get chat completion requests.

        Image columns are replaced with LazyImage proxies so that PIL images
        are not all decoded and held in memory at the same time.
        """
        dataset = self.get_dataset()
        image_cols = self._image_columns(dataset)

        if image_cols:
            # Create a view that does not auto-decode images, so iterating
            # over it won't materialise every PIL image into RAM.
            from datasets import Image as HFImage

            no_decode_ds = dataset.cast_column(
                image_cols[0], HFImage(decode=False)
            )
            for col in image_cols[1:]:
                no_decode_ds = no_decode_ds.cast_column(col, HFImage(decode=False))

            for idx in tqdm(
                range(len(no_decode_ds)),
                desc=f"Loading {self.dataset_name} [{self.dataset_split}]",
            ):
                row = no_decode_ds[idx]
                for col in image_cols:
                    row[col] = LazyImage(dataset, idx, column=col)
                self.interactions.append(self._to_interaction(row))
        else:
            for row in tqdm(
                dataset,
                desc=f"Loading {self.dataset_name} [{self.dataset_split}]",
            ):
                self.interactions.append(self._to_interaction(row))
