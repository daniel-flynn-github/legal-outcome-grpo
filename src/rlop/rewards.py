"""Verifiable reward functions for GRPO.

Each one takes a batch of completions in TRL's chat format and returns one reward per completion.
A perfect response earns 5.0.
"""

import re

from rlop.prompts import OUTCOMES, extract_answer

STRICT_FORMAT = re.compile(r"^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.DOTALL)
SOFT_FORMAT = re.compile(r"^.*<reasoning>.*?</reasoning>.*<answer>.*?</answer>.*$", re.DOTALL)


def _texts(completions) -> list[str]:
    return [completion[0]["content"] for completion in completions]


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """3.0 for predicting the real outcome of the case."""
    return [3.0 if extract_answer(text) == target else 0.0 for text, target in zip(_texts(completions), answer)]


def valid_answer_reward(completions, **kwargs) -> list[float]:
    """1.0 for answering with one of the two possible outcomes."""
    return [1.0 if extract_answer(text) in OUTCOMES else 0.0 for text in _texts(completions)]


def strict_format_reward(completions, **kwargs) -> list[float]:
    """0.5 if the response is exactly a reasoning block followed by an answer block."""
    return [0.5 if STRICT_FORMAT.match(text) else 0.0 for text in _texts(completions)]


def soft_format_reward(completions, **kwargs) -> list[float]:
    """0.5 if both blocks appear in order, whatever surrounds them."""
    return [0.5 if SOFT_FORMAT.match(text) else 0.0 for text in _texts(completions)]


REWARD_FUNCTIONS = [soft_format_reward, strict_format_reward, correctness_reward, valid_answer_reward]
