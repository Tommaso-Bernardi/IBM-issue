# watermark-eval

Measure how text watermarking perturbs LLM-generated text, and whether the
watermark is detectable.

For every question in the [HotPotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa)
validation set, the tool generates four answers with the same model and compares them
against the unwatermarked baseline:

| Variant | Watermark | Seed | Purpose |
|---|---|---|---|
| `base` | none | `seed + i` | unwatermarked reference answer |
| `control` | none | `seed + i + control_seed_offset` | independent unwatermarked sample; quantifies plain **sampling noise** |
| `synthid` | [SynthID Text](https://www.nature.com/articles/s41586-024-08025-4) | `seed + i` | measures the watermark's effect on the text |
| `kirchenbauer` | [Kirchenbauer et al.](https://arxiv.org/abs/2306.04634) | `seed + i` | measures the watermark's effect on the text |

The watermarked variants reuse the baseline seed so that their divergence from the
baseline isolates the watermark's effect on sampling. The control run uses a large seed
offset so it is an independent sample — with the same seed it would be token-identical
to the baseline and useless as a noise floor.

## Metrics

Divergence of each variant from the baseline answer of the same question:

- `hamming_*` — normalized Hamming distance between token-ID sequences (padded)
- `jaccard_*` — 1 − Jaccard similarity of lowercased word sets
- `bleu_*` — sentence BLEU of the variant against the baseline (100 = identical)
- `similarity_*` — cosine similarity of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings

Detectability (Kirchenbauer detector, z-threshold 3.0):

- `zscore_*` — detector z-score for each variant, including the baseline itself
  (baseline/control act as an empirical false-positive check)
- `detected_*` — thresholded detector prediction for each variant

Note that sampling (used for all variants, so the control can measure noise) dilutes the
watermark signal: z-scores grow roughly with the square root of the answer length, so short
answers can stay below the 3.0 threshold even when watermarked. Prefer the z-score over the
boolean for comparisons.

## Setup

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), and network access to download
models and the dataset.

```bash
uv sync
```

Note: `transformers>=5` is required — the `WatermarkingConfig(bias=...)` parameter used
here was called `delta` in transformers 4.x.

## Usage

```bash
uv run watermark-eval                          # defaults: Qwen2.5-1.5B-Instruct, 10 questions
uv run watermark-eval --n-questions 50 --seed 7 --output run1.csv
uv run watermark-eval --model Qwen/Qwen2.5-0.5B-Instruct --max-new-tokens 64
uv run python -m watermark_eval --help         # equivalent entry point
```

Options: `--model`, `--n-questions`, `--seed`, `--control-seed-offset`,
`--max-new-tokens`, `--device {auto,cpu,cuda,mps}`, `--output`.

The device defaults to `auto` (CUDA, then MPS, then CPU); bfloat16 is used on CUDA.
A full default run (10 questions × 4 variants × 256 tokens with a 1.5B model) is
intended for a GPU machine; use a smaller model or `--max-new-tokens` to smoke-test
on a laptop.

## Output schema (`results.csv`)

One row per question:

| Column | Meaning |
|---|---|
| `question` | dataset question |
| `answer_base`, `answer_control`, `answer_synthid`, `answer_kirchenbauer` | generated answers |
| `hamming_/jaccard_/bleu_/similarity_` + `control/synthid/kirchenbauer` | divergence vs the baseline |
| `zscore_base/control/synthid/kirchenbauer` | Kirchenbauer detector z-score |
| `detected_base/control/synthid/kirchenbauer` | Kirchenbauer detector prediction |

## Development

```bash
uv run pytest          # unit tests (metrics, config)
uv run ruff check .    # lint
uv run ruff format .   # format
```

Package layout: `src/watermark_eval/` — `config.py` (validated experiment configuration),
`metrics.py` (pure divergence metrics), `generation.py` (model loading and the four
watermarked/unwatermarked generations), `experiment.py` (orchestration, detection, CSV
output), `cli.py` (command line interface).
