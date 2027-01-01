# Reinforcement fine-tuning for legal outcome prediction

Fine-tuning Qwen-2.5-7B with GRPO, the reinforcement learning algorithm popularised by DeepSeek-R1, to predict whether an Indian appeal will be allowed or dismissed **and** explain its reasoning.

This was my master's dissertation project at the University of Glasgow (2025), carried out with the legal technology company [LexAii](https://lexaii.com/). The full write-up is in [research_paper_2469113f.pdf](research_paper_2469113f.pdf).

> **Note:** This repository has been reformatted since the dissertation was submitted. Notebooks and one-off scripts have been restructured into a package, some bugs have been fixed, and LexAii's case data has been removed, so it does not exactly match the version used for the paper. The paper itself is unchanged. Claude, Anthropic's AI assistant, was used for this reworking of the repository, not for the content of the project itself: the original research, experiments and paper.

## Approach

Few legal judgments come with labelled reasoning to learn from, but the outcome of every case is known. GRPO needs only that: the model writes several explanations for each case and is rewarded when its answer is correct.

```mermaid
flowchart LR
    J([Annotated<br/>judgments]) --> P[prepare<br/>keep what was known before<br/>the ruling, deduplicate,<br/>split by date]
    P --> X[extract<br/>Llama-3.3-70B lists<br/>laws and precedents]
    X --> E[enrich<br/>add web-searched<br/>summaries]
    P --> T
    E --> T[train<br/>GRPO + LoRA]
    T --> V[predict, score<br/>repeated sampling]
```

| Reward | Value | Given for |
| --- | ---: | --- |
| Correctness | 3.0 | Predicting the real outcome |
| Valid answer | 1.0 | Answering "allowed" or "dismissed" |
| Strict format | 0.5 | Only a reasoning block, then an answer block |
| Soft format | 0.5 | Both blocks present, whatever surrounds them |

Training ran on a single 80 GB A100, using Unsloth, TRL and vLLM.

## Results

Matthews correlation coefficient (MCC) from the paper, where 0 is chance and 1 is perfect. "Enriched" prompts include summaries of the relevant laws and precedents.

| Model | Human-annotated | Human-annotated, enriched | Machine-annotated | Machine-annotated, enriched |
| --- | ---: | ---: | ---: | ---: |
| Qwen-2.5-7B | 0.20 | 0.18 | -0.01 | 0.05 |
| **Qwen-2.5-7B + GRPO** | **0.28** | **0.25** | **0.03** | **0.12** |
| GPT-4o-mini | 0.15 | 0.32 | 0.11 | 0.11 |
| Llama-3.3-70B | 0.41 | 0.32 | 0.15 | 0.21 |

- GRPO improved the base model on all four datasets.
- The gains are modest. A model ten times larger still did better, and simple chain-of-thought prompting came close on the human-annotated data (0.25).
- The human-annotated evaluation set has only about 45 cases, and two legal experts who reviewed the reasoning often disagreed with each other.

## Running it

The case data belongs to LexAii and is not included, so the pipeline needs your own annotated judgments. The expected fields are in [datasets.py](src/rlop/datasets.py).

```bash
pip install -e ".[dev]"          # data preparation, scoring and tests
pip install -e ".[gpu,api]"      # extraction, training and prediction (Linux and CUDA)
```

Copy `.env.example` to `.env` and load it into your shell for the steps that call Linkup or OpenAI. Then:

```bash
python -m rlop prepare human judgments.json data/human
python -m rlop extract data/human data/human_references
python -m rlop enrich data/human data/human_references data/enriched_human
python -m rlop train configs/enriched_human.yaml
python -m rlop predict data/enriched_human models/enriched_human/merged predictions/grpo.jsonl
python -m rlop predict data/enriched_human gpt-4o-mini predictions/gpt.jsonl --openai
python -m rlop score predictions/*.jsonl
```

`pytest` runs the tests, which need no GPU, keys or data. The training, extraction and vLLM steps have not been rerun since the code was reformatted.

## Layout

| Path | Contents |
| --- | --- |
| `src/rlop/datasets.py`, `dedup.py` | Building, deduplicating and splitting the datasets |
| `src/rlop/enrichment/` | Extracting, normalising and summarising laws and precedents |
| `src/rlop/prompts.py`, `rewards.py`, `train.py` | GRPO fine-tuning |
| `src/rlop/evaluation/` | Sampling predictions and computing metrics |
| `configs/` | One training configuration per dataset |

## Differences from the paper

- The configurations follow the final training scripts, which used a constant learning rate after 10% warm-up and no explicit weight decay. The paper describes a linear schedule with 5% warm-up and 0.1 weight decay.
- The chain-of-thought and legal syllogism baselines, the significance tests and the text-similarity metrics are described in the paper but not included here.
