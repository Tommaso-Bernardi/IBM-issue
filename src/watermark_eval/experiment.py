"""Experiment orchestration: dataset, generation loop, metrics, detection, CSV output."""

import logging

import pandas as pd
import torch
from datasets import load_dataset
from numpy.typing import NDArray
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import WatermarkDetector

from watermark_eval.config import COMPARED_VARIANTS, VARIANTS, ExperimentConfig
from watermark_eval.generation import (
    GeneratedVariants,
    build_kirchenbauer_config,
    build_synthid_config,
    generate_variants,
    load_model,
    select_device,
)
from watermark_eval.metrics import (
    bleu_score,
    jaccard_distance,
    normalized_hamming_distance,
    pairwise_cosine_similarity,
)

logger = logging.getLogger(__name__)


class QuestionResult(BaseModel):
    """One CSV row: answers, divergence metrics against the baseline, and detection scores.

    Divergence metrics (``hamming``, ``jaccard``, ``bleu``, ``similarity``) compare each
    variant to the unwatermarked baseline for the same question. ``zscore`` and ``detected``
    are the Kirchenbauer detector's score and thresholded prediction for each variant,
    including the baseline itself (empirical false-positive check).
    """

    question: str
    answer_base: str
    answer_control: str
    answer_synthid: str
    answer_kirchenbauer: str

    hamming_control: float
    jaccard_control: float
    bleu_control: float
    similarity_control: float
    hamming_synthid: float
    jaccard_synthid: float
    bleu_synthid: float
    similarity_synthid: float
    hamming_kirchenbauer: float
    jaccard_kirchenbauer: float
    bleu_kirchenbauer: float
    similarity_kirchenbauer: float

    zscore_base: float
    zscore_control: float
    zscore_synthid: float
    zscore_kirchenbauer: float
    detected_base: bool
    detected_control: bool
    detected_synthid: bool
    detected_kirchenbauer: bool


def run_experiment(config: ExperimentConfig) -> pd.DataFrame:
    """Run the full experiment described by ``config`` and write the results CSV.

    Returns the assembled DataFrame (one row per question).
    """
    device = select_device(config.device)
    logger.info("Device: %s", device)
    logger.info("Loading model %s", config.model_name)
    model, tokenizer = load_model(config.model_name, device)

    wm_synthid = build_synthid_config(config)
    wm_kirchenbauer = build_kirchenbauer_config(config)
    # The detector must hash on the same device as generation: the green-list
    # computation seeds torch.randperm with a device-specific RNG, so a CPU
    # detector cannot see a watermark generated on MPS/CUDA (and vice versa).
    detector = WatermarkDetector(
        model_config=model.config, device=str(device), watermarking_config=wm_kirchenbauer
    )

    logger.info(
        "Loading dataset %s (%s, split=%s)",
        config.dataset_name,
        config.dataset_config,
        config.dataset_split,
    )
    dataset = load_dataset(config.dataset_name, config.dataset_config, split=config.dataset_split)
    n_questions = min(config.n_questions, len(dataset))
    logger.info(
        "Generating %d questions x %d variants, %d new tokens each",
        n_questions,
        len(VARIANTS),
        config.max_new_tokens,
    )

    generations: list[GeneratedVariants] = []
    for index in tqdm(range(n_questions), desc="Generating", unit="question"):
        question = dataset[index]["question"]
        generations.append(
            generate_variants(
                model,
                tokenizer,
                question,
                config.variant_seeds(index),
                config.max_new_tokens,
                wm_synthid,
                wm_kirchenbauer,
            )
        )

    logger.info("Encoding answers with %s", config.embedding_model_name)
    embeddings = _encode_variants(config, generations, device)
    similarities = {
        variant: pairwise_cosine_similarity(embeddings["base"], embeddings[variant])
        for variant in COMPARED_VARIANTS
    }

    results = [
        _build_result(index, generation, similarities, detector, device)
        for index, generation in enumerate(generations)
    ]
    frame = pd.DataFrame([result.model_dump() for result in results])
    frame.to_csv(config.output_path, index=False)
    logger.info("Wrote %d rows to %s", len(frame), config.output_path)
    return frame


def _encode_variants(
    config: ExperimentConfig, generations: list[GeneratedVariants], device: torch.device
) -> dict[str, NDArray]:
    """Encode every variant's answers with the sentence embedding model, batched.

    The embedder runs on CPU unless CUDA is available: the model is small, and
    CPU avoids MPS-specific issues in the encoder ops.
    """
    embedder_device = "cuda" if device.type == "cuda" else "cpu"
    embedder = SentenceTransformer(config.embedding_model_name, device=embedder_device)
    return {
        variant: embedder.encode(
            [generation.texts[variant] for generation in generations], batch_size=64
        )
        for variant in VARIANTS
    }


def _build_result(
    index: int,
    generation: GeneratedVariants,
    similarities: dict[str, NDArray],
    detector: WatermarkDetector,
    device: torch.device,
) -> QuestionResult:
    """Assemble the result row for one question from its generations and embeddings."""
    ids = generation.ids
    texts = generation.texts

    fields: dict[str, str | float | bool] = {
        "question": generation.question,
        "answer_base": texts["base"],
        "answer_control": texts["control"],
        "answer_synthid": texts["synthid"],
        "answer_kirchenbauer": texts["kirchenbauer"],
    }
    for variant in COMPARED_VARIANTS:
        fields[f"hamming_{variant}"] = normalized_hamming_distance(ids["base"], ids[variant])
        fields[f"jaccard_{variant}"] = jaccard_distance(texts["base"], texts[variant])
        fields[f"bleu_{variant}"] = bleu_score(texts["base"], texts[variant])
        fields[f"similarity_{variant}"] = float(similarities[variant][index])
    for variant in VARIANTS:
        z_score, detected = _detect(detector, ids[variant], device)
        fields[f"zscore_{variant}"] = z_score
        fields[f"detected_{variant}"] = detected

    return QuestionResult(**fields)  # type: ignore[arg-type]


def _detect(
    detector: WatermarkDetector, generated_ids: list[int], device: torch.device
) -> tuple[float, bool]:
    """Run the Kirchenbauer detector on one prompt-stripped generation.

    The input tensor is placed on the detector's device (see ``run_experiment``
    for why the detector shares the generation device). Empty generations (model
    emitted EOS immediately) score 0.0 / not detected.
    """
    if not generated_ids:
        return 0.0, False
    input_ids = torch.tensor([generated_ids], dtype=torch.long, device=device)
    output = detector(input_ids, return_dict=True)
    assert output.z_score is not None and output.prediction is not None
    return float(output.z_score[0]), bool(output.prediction[0])
