"""Outcome prediction metrics, for each run and for a majority vote over all runs.

Predictions that are not a valid outcome are counted, and left out of the other metrics.
"""

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef

from rlop.prompts import OUTCOMES


def score(answers: list[str], predictions: list[str]) -> dict[str, float]:
    pairs = [(a.lower(), p) for a, p in zip(answers, predictions) if p in OUTCOMES]
    truth, predicted = zip(*pairs) if pairs else ((), ())
    if not pairs:
        raise ValueError("there are no valid predictions to score")
    return {
        "Accuracy": accuracy_score(truth, predicted),
        "Balanced accuracy": balanced_accuracy_score(truth, predicted),
        "MCC": matthews_corrcoef(truth, predicted),
        "Macro F1": f1_score(truth, predicted, average="macro"),
        "Micro F1": f1_score(truth, predicted, average="micro"),
        "Invalid": len(answers) - len(pairs),
    }


def score_runs(results: list[dict]) -> dict[str, tuple[float, float]]:
    """Mean and standard deviation of each metric over the runs."""
    answers = [result["answer"] for result in results]
    runs = zip(*(result["predicted"] for result in results), strict=True)
    scores = [score(answers, [prediction.strip().lower() for prediction in run]) for run in runs]
    return {name: (np.mean([s[name] for s in scores]), np.std([s[name] for s in scores])) for name in scores[0]}


def score_majority_vote(results: list[dict]) -> dict[str, float]:
    votes = [Counter(result["predicted"]).most_common(1)[0][0].strip().lower() for result in results]
    return score([result["answer"] for result in results], votes)


def markdown_table(results_by_model: dict[str, list[dict]]) -> str:
    rows = []
    for model, results in results_by_model.items():
        majority = score_majority_vote(results)
        cells = [f"{mean:.2f} ± {std:.2f} ({majority[name]:.2f})" for name, (mean, std) in score_runs(results).items()]
        rows.append(f"| {model} | " + " | ".join(cells) + " |")
    header = ["Model", *score_runs(next(iter(results_by_model.values())))]
    return "\n".join([f"| {' | '.join(header)} |", "| --- |" + " ---: |" * (len(header) - 1), *rows])
