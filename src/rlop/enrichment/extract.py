"""Listing the laws and precedents that each judgment mentions, using a local LLM with guided decoding."""

from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "casperhansen/llama-3.3-70b-instruct-awq"


class Provision(BaseModel):
    type_of_provision: str
    provision_number: int | None = None
    provision_sub1: str | None = None
    provision_sub2: str | None = None


class Law(BaseModel):
    law_name: str
    law_provision: Provision
    law_date: str


class Precedent(BaseModel):
    precedent_name: str
    precedent_date: str


class PrecedentsAndLaws(BaseModel):
    laws: list[Law] | None = []
    precedents: list[Precedent] | None = []


SCHEMA = PrecedentsAndLaws.model_json_schema()

SYSTEM_PROMPT = f"""
You are a helpful legal assistant who identifies laws and precedents mentioned in text. 
Only return laws or precedents explicitly mentioned. Do not include dates in the name fields.
If a law includes a provision, represent it with a single object that has:
- "type_of_provision": a string indicating "Section", "Article", "Order", "Other", or "Not Mentioned"
- "number": the numeric identifier (if applicable)
- "provision_sub1", "provision_sub2": strings representing subfields (or "None" if not mentioned).
For example, Section 2.1)(a) would have "number": 2, "provision_sub1": "1", "provision_sub2: "a"
If mutliple provisions for one law are included, return them as seperate law objects.
If a law is mentioned without a provision, return it with "type_of_provision": "Not Mentioned".
If a law is mentioned without a date, return it with "law_date": "Not Mentioned".
If a precedent is mentioned, return it with "precedent_name" and "precedent_date".
If a precedent is mentioned without a date, return it with "precedent_date": "Not Mentioned".
If no laws or precedents are mentioned, return empty lists
DONT STATE THE SAME LAW-PROVISION-SUB-SUB2 COMBINATION MULTIPLE TIMES
RETURN AT MOST 20 LAWS
Return your response in the following json schema: {SCHEMA}
""".strip()  # noqa: W291


def build_prompt(judgment: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Extract any mentioned laws or precedents in the following case: {judgment.strip()}",
        },
    ]


def parse(response: str) -> dict:
    """One case's references. A response cut off mid-JSON counts as no references, so cases stay aligned."""
    try:
        found = PrecedentsAndLaws.model_validate_json(response.strip())
    except ValidationError:
        return {"laws": [], "precedents": []}
    return {
        "laws": [
            {
                "name": law.law_name,
                "provision_type": law.law_provision.type_of_provision,
                "number": str(law.law_provision.provision_number),
                "sub1": law.law_provision.provision_sub1,
                "sub2": law.law_provision.provision_sub2,
            }
            for law in found.laws or []
            if law.law_provision.provision_number  # a whole act is too broad to summarise usefully
        ],
        "precedents": [p.precedent_name for p in found.precedents or [] if p.precedent_name != "None"],
    }


def extract_references(judgments: list[str], model: str = DEFAULT_MODEL, max_tokens: int = 20_000) -> list[dict]:
    """References for each judgment, in the same order."""
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    llm = LLM(model, max_model_len=100_000)
    sampling = SamplingParams(guided_decoding=GuidedDecodingParams(json=SCHEMA), temperature=0.1, max_tokens=max_tokens)
    outputs = llm.chat([build_prompt(judgment) for judgment in judgments], sampling_params=sampling)
    return [parse(output.outputs[0].text) for output in outputs]
