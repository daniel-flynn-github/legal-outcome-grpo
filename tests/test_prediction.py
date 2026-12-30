import pytest

from rlop.evaluation.generate import predict
from rlop.evaluation.metrics import markdown_table, score_majority_vote, score_runs
from rlop.prompts import build_prompt, extract_answer
from rlop.rewards import REWARD_FUNCTIONS

GOOD = "<reasoning>\nBecause.\n</reasoning>\n<answer>\nallowed\n</answer>"


def total_reward(text, answer="allowed"):
    completions = [[{"content": text}]]
    return sum(reward(prompts=None, completions=completions, answer=[answer])[0] for reward in REWARD_FUNCTIONS)


@pytest.mark.parametrize(
    "text, reward",
    [
        (GOOD, 5.0),
        (GOOD.replace("allowed", "dismissed"), 2.0),  # well formed but wrong
        ("Sure! " + GOOD, 4.5),  # extra text breaks only the strict format
        (GOOD.replace("allowed", "undecided"), 1.0),
        ("allowed", 4.0),  # right answer without any tags
        ("no idea", 0.0),
    ],
)
def test_rewards(text, reward):
    assert total_reward(text) == reward


def test_extract_answer_uses_the_last_tag():
    assert extract_answer("<answer>dismissed</answer> no, <answer> allowed </answer>") == "allowed"


def test_predict_samples_again_until_answers_are_valid():
    replies = iter([[[GOOD, "undecided"], ["maybe", GOOD]], [["unsure"], [GOOD]], [["<answer>Dismissed</answer>"]]])
    seen = []

    def generate(prompts, n):
        seen.append((prompts, n))
        return next(replies)

    results = predict(["case a", "case b"], ["allowed", "dismissed"], generate, runs=2)
    assert [result["predicted"] for result in results] == [["allowed", "dismissed"], ["allowed", "allowed"]]
    assert seen[1] == ([build_prompt("case a"), build_prompt("case b")], 1)
    assert seen[2] == ([build_prompt("case a")], 1)


def test_metrics():
    results = [
        {"answer": "allowed", "predicted": ["allowed", "allowed", "dismissed"]},
        {"answer": "allowed", "predicted": ["allowed", "undecided", "allowed"]},
        {"answer": "dismissed", "predicted": ["dismissed", "allowed", "dismissed"]},
        {"answer": "dismissed", "predicted": ["dismissed", "dismissed", "dismissed"]},
    ]
    runs = score_runs(results)
    assert runs["Accuracy"][0] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)
    assert runs["Invalid"][0] == pytest.approx(1 / 3)
    assert score_majority_vote(results)["MCC"] == 1
    assert markdown_table({"model": results}).count("\n") == 2
