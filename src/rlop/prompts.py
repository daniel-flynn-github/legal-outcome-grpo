"""The prompt used for training and evaluation, and how to read an answer out of a response."""

OUTCOMES = ("allowed", "dismissed")

SYSTEM_PROMPT = """
A conversation between User and a Legal Assistant. The user presents an appeal case, and the Assistant predicts the outcome.
The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. 
The answer can be 'allowed' or 'dismissed'.
The reasoning process and answer are enclosed within <reasoning> </reasoning> and <answer> </answer> tags, respectively, i.e., 
<reasoning> reasoning process here </reasoning> <answer> answer here </answer>.
"""  # noqa: E501, W291


def build_prompt(case_record: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Case Record: " + case_record},
    ]


def extract_answer(response: str) -> str:
    """Text inside the last <answer> tag, or the whole response if there is no tag."""
    return response.split("<answer>")[-1].split("</answer>")[0].strip()
