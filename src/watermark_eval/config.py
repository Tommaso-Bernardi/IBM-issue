"""Experiment configuration."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DeviceChoice = Literal["auto", "cpu", "cuda", "mps"]

#: Generation variants produced for every question.
VARIANTS = ("base", "control", "synthid", "kirchenbauer")

#: Watermark variants compared against the unwatermarked baseline.
COMPARED_VARIANTS = ("control", "synthid", "kirchenbauer")

DEFAULT_SYNTHID_KEYS = [654, 400, 836, 123, 340, 443, 597, 160, 57]


class ExperimentConfig(BaseModel):
    """Validated configuration for one watermarking experiment run."""

    model_config = ConfigDict(frozen=True)

    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    n_questions: int = Field(
        default=10, gt=0, description="Number of dataset questions to elaborate"
    )
    seed: int = Field(default=42, ge=0, description="Base random seed; question i uses seed + i")
    control_seed_offset: int = Field(
        default=100_000,
        gt=0,
        description="Seed offset for the unwatermarked control run, so it is an independent sample",
    )
    max_new_tokens: int = Field(default=256, gt=0)
    output_path: Path = Path("results.csv")
    device: DeviceChoice = "auto"

    dataset_name: str = "hotpotqa/hotpot_qa"
    dataset_config: str = "distractor"
    dataset_split: str = "validation"
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    synthid_keys: list[int] = Field(default_factory=lambda: list(DEFAULT_SYNTHID_KEYS))
    synthid_ngram_len: int = Field(default=5, ge=1)

    kirchenbauer_bias: float = Field(
        default=2.5, gt=0, description="Logit bias added to green-list tokens"
    )
    kirchenbauer_greenlist_ratio: float = Field(
        default=0.25, gt=0.0, lt=1.0, description="Fraction of the vocabulary in the green list"
    )
    kirchenbauer_seeding_scheme: Literal["lefthash", "selfhash"] = "selfhash"

    def variant_seeds(self, index: int) -> dict[str, int]:
        """Random seed for each variant of question ``index``.

        The watermarked variants reuse the baseline seed so that their divergence
        from the baseline isolates the watermark's effect on sampling. The control
        run uses a large seed offset so it is an independent sample, quantifying
        plain sampling noise (with the same seed it would be token-identical to
        the baseline and useless as a noise floor).
        """
        base = self.seed + index
        return {
            "base": base,
            "control": base + self.control_seed_offset,
            "synthid": base,
            "kirchenbauer": base,
        }
