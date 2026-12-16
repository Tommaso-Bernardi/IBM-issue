"""Model loading and watermarked/unwatermarked text generation."""

import logging

import torch
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    SynthIDTextWatermarkingConfig,
    WatermarkingConfig,
    set_seed,
)

from watermark_eval.config import VARIANTS, ExperimentConfig

logger = logging.getLogger(__name__)


class GeneratedVariants(BaseModel):
    """Raw generation outputs for one question, one entry per variant.

    ``ids`` are the prompt-stripped token IDs (needed for Hamming distance and
    watermark detection); ``texts`` are the decoded answers.
    """

    question: str
    ids: dict[str, list[int]]
    texts: dict[str, str]


def select_device(choice: str) -> torch.device:
    """Resolve the torch device, preferring GPU then MPS when ``choice`` is ``auto``."""
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(
    model_name: str, device: torch.device
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load the causal LM and its tokenizer on ``device``.

    On CUDA the model is dispatched with ``device_map="auto"`` (requires
    accelerate) and must not be moved afterwards; elsewhere it is loaded and
    moved with ``.to()``. bfloat16 is only used on CUDA.
    """
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if device.type == "cuda":
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    return model, tokenizer


def build_synthid_config(config: ExperimentConfig) -> SynthIDTextWatermarkingConfig:
    """SynthID Text watermarking configuration derived from the experiment config."""
    return SynthIDTextWatermarkingConfig(
        keys=list(config.synthid_keys), ngram_len=config.synthid_ngram_len
    )


def build_kirchenbauer_config(config: ExperimentConfig) -> WatermarkingConfig:
    """Kirchenbauer-style watermarking configuration derived from the experiment config."""
    return WatermarkingConfig(
        bias=config.kirchenbauer_bias,
        greenlist_ratio=config.kirchenbauer_greenlist_ratio,
        seeding_scheme=config.kirchenbauer_seeding_scheme,
    )


def generate_variants(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    question: str,
    seeds: dict[str, int],
    max_new_tokens: int,
    wm_synthid: SynthIDTextWatermarkingConfig,
    wm_kirchenbauer: WatermarkingConfig,
) -> GeneratedVariants:
    """Generate the four variants (base, control, synthid, kirchenbauer) for one question.

    Each generation is seeded immediately before its ``generate`` call, and the
    prompt tokens are stripped from the returned IDs.
    """
    messages = [{"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    prompt_len = inputs["input_ids"].shape[-1]

    watermarking_configs: dict[str, SynthIDTextWatermarkingConfig | WatermarkingConfig | None] = {
        "base": None,
        "control": None,
        "synthid": wm_synthid,
        "kirchenbauer": wm_kirchenbauer,
    }

    ids: dict[str, list[int]] = {}
    texts: dict[str, str] = {}
    for variant in VARIANTS:
        set_seed(seeds[variant])
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            watermarking_config=watermarking_configs[variant],
        )
        generated_ids = outputs[0][prompt_len:].tolist()
        ids[variant] = generated_ids
        texts[variant] = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return GeneratedVariants(question=question, ids=ids, texts=texts)
