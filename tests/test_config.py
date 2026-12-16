"""Unit tests for the experiment configuration model."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from watermark_eval.config import DEFAULT_SYNTHID_KEYS, VARIANTS, ExperimentConfig


def test_config_defaults_preserve_original_script_settings():
    config = ExperimentConfig()

    assert config.model_name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.n_questions == 10
    assert config.seed == 42
    assert config.max_new_tokens == 256
    assert config.output_path == Path("results.csv")
    assert config.synthid_keys == DEFAULT_SYNTHID_KEYS
    assert config.synthid_ngram_len == 5
    assert config.kirchenbauer_bias == 2.5
    assert config.kirchenbauer_greenlist_ratio == 0.25
    assert config.kirchenbauer_seeding_scheme == "selfhash"


def test_config_partial_override_keeps_other_defaults():
    config = ExperimentConfig(n_questions=3)

    assert config.n_questions == 3
    assert config.seed == 42


@pytest.mark.parametrize("n_questions", [0, -1])
def test_config_rejects_non_positive_question_count(n_questions):
    with pytest.raises(ValidationError):
        ExperimentConfig(n_questions=n_questions)


@pytest.mark.parametrize("greenlist_ratio", [0.0, 1.0, 1.5])
def test_config_rejects_out_of_range_greenlist_ratio(greenlist_ratio):
    with pytest.raises(ValidationError):
        ExperimentConfig(kirchenbauer_greenlist_ratio=greenlist_ratio)


def test_config_rejects_unknown_device():
    with pytest.raises(ValidationError):
        ExperimentConfig(device="tpu")


def test_config_rejects_unknown_seeding_scheme():
    with pytest.raises(ValidationError):
        ExperimentConfig(kirchenbauer_seeding_scheme="middlehash")


def test_config_is_frozen():
    config = ExperimentConfig()

    with pytest.raises(ValidationError, match="frozen"):
        config.seed = 99


def test_variant_seeds_share_baseline_seed_except_control():
    config = ExperimentConfig(seed=42, control_seed_offset=100_000)

    seeds = config.variant_seeds(3)

    assert set(seeds) == set(VARIANTS)
    assert seeds["base"] == 45
    assert seeds["synthid"] == 45
    assert seeds["kirchenbauer"] == 45
    assert seeds["control"] == 100_045


def test_variant_seeds_advance_per_question():
    config = ExperimentConfig(seed=42)

    assert config.variant_seeds(0)["base"] == 42
    assert config.variant_seeds(1)["base"] == 43
