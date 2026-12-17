# Longitudinal State Annotation for Bipolar Disorder

Prompts, code, and synthetic demo inputs accompanying our paper on a
few-shot prompt-based LLM method for longitudinal mood-state annotation of
Reddit posts for bipolar disorder (BD) research, published in the proceedings
of BESC 2026 (13th International Conference on Behavioural and Social
Computing, Lecture Notes in Computer Science, vol. 17175, Springer).
External validation uses the BD-Risk dataset (Lee et al., NAACL 2024).

The repository also holds the training and evaluation code of the follow-up
work, which trains small local models on the resulting period-level labels to
detect the dominant state and the trend direction of a 14-day period (see
[Trend Detection Models](#trend-detection-models)).

**Paper:** [doi:10.1007/978-981-92-6910-5_13](https://doi.org/10.1007/978-981-92-6910-5_13)

## Overview

The method annotates Reddit posts at two temporal granularities, grounded in
DSM-5 episode criteria and requiring no task-specific training data at
inference time:

- **Per-post mood state**: MANIC / HYPOMANIC / DEPRESSIVE / STABLE (with
  UNCERTAIN as a defensive fallback).
- **14-day period trend**: dominant state + trend direction (NO_TREND,
  FLUCTUATING, TOWARDS_DEPRESSION, TOWARDS_MANIA) + DSM-5 specifiers + change
  points.

Two supporting prompts handle BD-patient verification (is the author a
self-identified, diagnosed BD patient?) and PII de-identification of post text.

## Repository Layout

```
.
├── README.md
├── LICENSE
├── main.py                       # CLI: python main.py {single|trend|verify|deid} | model <step>
├── pyproject.toml                # uv-based; requirements.txt as fallback
├── requirements.txt
├── requirements-trend.txt
├── .env.example                  # provider + API key configuration
├── prompts/
│   ├── batch_single.md           # per-post state classification
│   ├── trend_analysis.md         # 14-day period trend
│   ├── patient_verification.md   # BD-patient verification
│   └── deidentify.md             # PII de-identification
├── src/
│   ├── llm_client.py             # minimal two-provider client (OpenAI-compatible / Gemini)
│   ├── prompts_loader.py
│   ├── render.py                 # rich-console rendering of demo output
│   ├── schemas.py                # pydantic output contracts
│   ├── labeling/
│   │   ├── label_single.py
│   │   ├── label_trend.py
│   │   ├── verify_patients.py
│   │   └── deidentify.py
│   └── trend_model/              # period-level trend detection models (training + evaluation)
├── data/
│   └── demo_synthetic/           # fully synthetic demo inputs (no real PII)
└── tests/                        # hermetic unit tests (no API/SDK required)
```

## Setup

- Python 3.11+
- `uv sync` (or `pip install -r requirements.txt`)
- `cp .env.example .env` and configure a provider:
  - **OpenAI-compatible** (default; OpenRouter / OpenAI / Azure): set
    `LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL_NAME`.
  - **Google AI official**: set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and
    optionally `GEMINI_MODEL_NAME`.

The paper's primary annotator is Gemini 3.1 Pro. The cross-model evaluation
runs the identical prompt on Gemini 3.5 Flash, Claude Opus 4.8, GLM-5.1,
DeepSeek V4 Pro, and GPT-5.5, all reachable through the two providers above.

## Quick Start

Each command runs one prompt on a fully synthetic input under
`data/demo_synthetic/` and prints the result:

```bash
python main.py single   # per-post state classification
python main.py trend    # 14-day period trend
python main.py verify   # BD-patient verification
python main.py deid     # PII de-identification (prints tagged text)
```

## Prompts

| File | Role | Output |
|---|---|---|
| `prompts/batch_single.md` | Per-post state classification | `{state, opposite_pole_symptoms, specifiers, confidence, reasoning}` |
| `prompts/trend_analysis.md` | 14-day period trend | `{dominant_state, trend_direction, opposite_pole_symptoms, specifiers, trend_summary, change_points, confidence}` |
| `prompts/patient_verification.md` | BD-patient verification | `{verification_status, confidence, diagnosis_type, diagnosis_evidence, evidence_post_count, exclusion_flags, reasoning}` |
| `prompts/deidentify.md` | PII de-identification | tagged text with `<IDENT>` / `<QUASI>` / `<CONTACT>` / `<LINK>` / `<PID>` spans |

## Trend Detection Models

`src/trend_model/` trains models that predict the two period-level labels
(trend direction, 4 classes; dominant state, 5 classes) from the posts of a
14-day period, using the LLM annotations as training labels (pseudo-labels).
Every run uses author-grouped 5-fold cross-validation, so each period is scored
by a model that never saw a period of the same author.

| Module | Role |
|---|---|
| `data.py` | reads periods, posts and labels from the corpus database |
| `synthetic.py` | writes a small synthetic database in the same layout |
| `encode.py`, `model.py`, `train.py` | frozen post encoder + temporal head (mean pooling, GRU, Transformer, difference-pooling Transformer); `count` is a text-free post-count baseline |
| `finetune.py` | fine-tunes a long-context model on the whole period text (ModernBERT end-to-end, or a decoder LLM with LoRA and a classification head) |
| `sft.py` | generative chain-of-thought variant of the LoRA fine-tuning |
| `zeroshot.py` | zero-shot labels from a local LLM with the annotation prompt |
| `post_state.py`, `two_stage.py` | post-state classifier and the two-stage reference model |
| `stack.py` | averages (head `mean`) or stacks the predictions of several runs |
| `report.py`, `evaluate.py` | re-score saved predictions: macro-F1 against the pseudo-labels, agreement with the psychiatrists' labels, author-level bootstrap intervals and paired differences |
| `learning_curve.py` | performance against the amount of training data (`--train-frac` runs) |

Each module is a step of `python main.py model <step> [options]`; the options
are passed on unchanged, so `python main.py model train --help` is the same as
`python -m src.trend_model.train --help`. (`python main.py trend` is the
period-level *annotation* runner, not a model step.)

### Setup

```bash
pip install -r requirements-trend.txt   # torch, transformers, peft, scikit-learn, matplotlib
# or, with uv:
uv sync --extra trend
```

The `model` steps need only these packages, not the annotation dependencies.
`zeroshot.py` additionally needs vLLM; run it in its own environment.

### Input data

The corpus database is not released. `data.py` expects a SQLite file with the
tables below (`synthetic.py` holds the exact `CREATE TABLE` statements):

| Table | Columns read |
|---|---|
| `authors` | `id`, `verification_status` (`verified` / `probable` authors are used) |
| `submissions` | `reddit_id`, `author_id`, `title`, `selftext`, `created_utc`, `is_deleted` |
| `comments` | `reddit_id`, `author_id`, `body`, `created_utc`, `submission_id`, `parent_id`, `is_deleted` |
| `analysis_records` | `id`, `author_id`, `strategy`, `prompt_version`, `is_outdated`, `llm_result` (the JSON returned by the prompt), `time_window_start` |
| `analysis_targets` | `analysis_id`, `reddit_id`, `target_type` (the posts covered by an annotation) |

The psychiatrists' labels are read from a directory given with `--expert-dir`
(`records.json` and `users.json` of the annotation tool). They are not released
either; without them the scripts report the scores against the pseudo-labels only.

To try the pipeline end to end on synthetic data (the scores are meaningless):

```bash
python main.py model synthetic --out runs/synthetic.db
python main.py model train --db runs/synthetic.db --head count mean gru transformer --seeds 1 --out runs/trend_model/smoke
python main.py model report runs/trend_model/smoke
```

### Reported configurations

All commands take `--db <corpus.db>` and `--expert-dir <dir>`; outputs go to
`runs/trend_model/<name>` (`oof_predictions.csv`, `oof_probs.npz`, `metrics.json`).

```bash
# Frozen all-mpnet-base-v2 + temporal heads, and the post-count baseline
python main.py model train --head count mean gru transformer --seeds 3 --out runs/trend_model/base

# ModernBERT fine-tuned on the period text (1,024 tokens)
python main.py model finetune --max-length 1024 --seeds 3 --out runs/trend_model/modernbert

# Instruction-aware embeddings (Qwen3-Embedding) + replied-to posts, three heads averaged (head "ens")
python main.py model train --encoder Qwen/Qwen3-Embedding-4B --pooling eos --max-length 512 \
  --embed-instruct clinical --parent-chars 160 \
  --head mean gru transformer diff_transformer --ensemble gru transformer diff_transformer \
  --seeds 3 --out runs/trend_model/qwen4b_parent

# Qwen3-4B with LoRA and a classification head: current period + replied-to posts
COMMON="--model Qwen/Qwen3-4B --lora-r 16 --pooling last --bf16 --max-length 8192 --batch-size 4 --grad-accum 2 \
  --lr 1e-4 --head-lr 3e-4 --epochs 4 --cw-power 0.5 --label-smoothing 0.05 --instruction --select-on trend \
  --state-weight 0.3 --dev-frac 0 --seeds 3 --head-name llm_lora"
python main.py model finetune $COMMON --parent-chars 160 --out runs/trend_model/lora_current
# ... plus the last three posts of the previous period
python main.py model finetune $COMMON --parent-chars 160 --prev-posts 3 --out runs/trend_model/lora_prior
# Average of the two inputs over all seeds (head "mean")
python main.py model stack lora_current:llm_lora lora_prior:llm_lora --out lora_fused

# Generative chain-of-thought fine-tuning
python main.py model sft --model Qwen/Qwen3-4B --lora-r 16 --bf16 --max-length 8192 --max-new-tokens 280 \
  --batch-size 4 --grad-accum 2 --lr 1e-4 --epochs 4 --cw-power 0.5 --state-weight 0.3 --think-weight 0.5 \
  --dev-frac 0 --seeds 3 --out runs/trend_model/lora_cot

# Zero-shot reference and the two-stage reference model
python main.py model zeroshot --model Qwen/Qwen3-4B --thinking --out runs/trend_model/zeroshot_qwen3_4b_think
python main.py model two_stage --seeds 3 --out runs/trend_model/two_stage

# Scores, intervals and paired comparison
python main.py model report runs/trend_model/base runs/trend_model/lora_fused
python main.py model evaluate --baseline lora_current:llm_lora lora_fused:mean
```

For the learning curve, run `train.py` / `finetune.py` with
`--train-frac <f> --seeds 5 --out <set>/frac_<f>` for each fraction and pass the
set directories to `learning_curve.py`.

Generated reasoning traces and raw zero-shot outputs quote the posts; `sft.py`
and `zeroshot.py` write them to `--raw-dir`, outside the repository by default.

## Data

- `data/demo_synthetic/`: fully synthetic inputs for the runnable demo (no real
  PII); the synthetic examples mirror those documented in the prompts.
- The BD-labeled Reddit corpus, the psychiatrists' labels and the trained
  model weights are not released; this repository provides the methodology
  (prompts and code) only.
- The BD-Risk dataset (used for external validation) is NOT included; obtain it
  through the original authors' request-access process (Lee et al., NAACL 2024).

## Ethics

This study conducts secondary analysis of publicly available Reddit posts and
the BD-Risk dataset. The research plan was reviewed and approved by the
Research Ethics Committee of the Institute of Library, Information and Media
Science, University of Tsukuba (approval no. 25-188). No corpus data,
psychiatrist labels, or trained model weights are released; this repository
provides only prompts, code, and synthetic demo inputs. All outputs are
text-based estimates and do not constitute clinical diagnoses.

## Acknowledgments

This work was supported by JSPS KAKENHI Grant Number JP26K21393 and by the
MHLW Health, Labour and Welfare Sciences Research Grants, Grant Number
JPMH25IA1012.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite:

> Jiefeng Lin, Koichiro Watanabe, and Shuntaro Yada.
> Few-Shot Prompt-Based Longitudinal Mood State Analysis of Bipolar Disorder on Social Media.
> In *Behavioural and Social Computing (BESC 2026)*, Lecture Notes in Computer
> Science, vol. 17175, pp. 221–241. Springer, Singapore, 2027.
> https://doi.org/10.1007/978-981-92-6910-5_13

```bibtex
@inproceedings{lin2026fewshot,
  title     = {Few-Shot Prompt-Based Longitudinal Mood State Analysis of Bipolar Disorder on Social Media},
  author    = {Lin, Jiefeng and Watanabe, Koichiro and Yada, Shuntaro},
  booktitle = {Behavioural and Social Computing: 13th International Conference, BESC 2026, Bangkok, Thailand, October 26--28, 2026, Proceedings, Part I},
  editor    = {Zhang, Jianwei and Chinnasarn, Krisana and Chen, Yang and Liu, Jianquan and Aramvith, Supavadee and Li, Yidong and Xu, Guandong},
  series    = {Lecture Notes in Computer Science},
  volume    = {17175},
  pages     = {221--241},
  publisher = {Springer},
  address   = {Singapore},
  year      = {2027},
  doi       = {10.1007/978-981-92-6910-5_13}
}
```
