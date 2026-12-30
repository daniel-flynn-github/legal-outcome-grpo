"""Sampling several predictions per case, from a local model or from OpenAI."""

from collections.abc import Callable

from rlop.prompts import OUTCOMES, build_prompt, extract_answer

TEMPERATURE, TOP_P = 0.6, 0.95

# Takes a list of chat prompts and a number of samples, and returns the sampled texts for each prompt.
Generate = Callable[[list[list[dict]], int], list[list[str]]]


def vllm_generator(model: str) -> Generate:
    from vllm import LLM, SamplingParams

    llm = LLM(model, max_model_len=20_000)

    def generate(prompts, n):
        sampling = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=32_768, n=n)
        return [[output.text for output in result.outputs] for result in llm.chat(prompts, sampling_params=sampling)]

    return generate


def openai_generator(model: str = "gpt-4o-mini") -> Generate:
    """Reads the key from the OPENAI_API_KEY environment variable."""
    from openai import OpenAI

    client = OpenAI()

    def generate(prompts, n):
        responses = [
            client.chat.completions.create(model=model, messages=prompt, temperature=TEMPERATURE, top_p=TOP_P, n=n)
            for prompt in prompts
        ]
        return [[choice.message.content for choice in response.choices] for response in responses]

    return generate


def predict(
    records: list[str],
    targets: list[str],
    generate: Generate,
    runs: int = 10,
    reprompt: bool = True,
    attempts: int = 50,
) -> list[dict]:
    """Sample `runs` predictions per case. With `reprompt`, sample again wherever the answer is not a valid outcome."""
    prompts = [build_prompt(record) for record in records]
    results = [
        {"answer": target, "outputs": outputs, "predicted": [extract_answer(output).lower() for output in outputs]}
        for target, outputs in zip(targets, generate(prompts, runs))
    ]
    for _ in range(attempts if reprompt else 0):
        invalid = [
            (case, run)
            for case, result in enumerate(results)
            for run, prediction in enumerate(result["predicted"])
            if prediction not in OUTCOMES
        ]
        if not invalid:
            break
        for (case, run), (output,) in zip(invalid, generate([prompts[case] for case, _ in invalid], 1)):
            results[case]["outputs"][run] = output
            results[case]["predicted"][run] = extract_answer(output).lower()
    return results
