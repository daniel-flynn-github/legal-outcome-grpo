"""Summarising laws and precedents with the Linkup web search API."""

import json
import re
import time
from collections import deque
from collections.abc import Callable, Iterator

LAWS_PER_QUERY = 5
PRECEDENTS_PER_QUERY = 3
CALLS_PER_SECOND = 20

LAW_QUERY = """Research the following laws from the Indian Legal Domain based on their names. Your response should be under 200 words in a single paragraph format per law. Be as technical and rigorous as possible, describing exactly the conditions specified in each law. If you cannot find reliable information on a law, simply reply with 'No information found'.
Laws: {items}."""  # noqa: E501

PRECEDENT_QUERY = """Research the precedent set in the following cases from the Indian Legal Domain based off the name of the case. Your response should be under 300 words in a single paragraph format per precedent. Try and cover all the precedent established in the case. Be as technical and rigorous as possible, and use legal language. If you cannot find reliable information on the case, simply reply with 'No information found'. Return the extracted information for each case in a field named as the associated case id.
Precedents: {items}."""  # noqa: E501

Search = Callable[[str, dict], dict]


def linkup_search() -> Search:
    """A rate-limited search function. Reads the key from the LINKUP_API_KEY environment variable."""
    from linkup import LinkupClient

    client = LinkupClient()
    recent_calls: deque[float] = deque(maxlen=CALLS_PER_SECOND)

    def search(query: str, schema: dict) -> dict:
        if len(recent_calls) == CALLS_PER_SECOND:
            time.sleep(max(0.0, 1 - (time.monotonic() - recent_calls[0])))
        recent_calls.append(time.monotonic())
        return client.search(
            query=query, depth="standard", output_type="structured", structured_output_schema=json.dumps(schema)
        )

    return search


def _batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _query(search: Search, template: str, fields: dict[str, str], items: str) -> dict[str, str]:
    """Ask for one field per name. Returns the summaries that were found, by name."""
    schema = {
        "type": "object",
        "properties": {
            field: {"type": "string", "description": f"The information found about {name}"}
            for field, name in fields.items()
        },
    }
    response = search(template.format(items=items), schema)
    return {name: response[field] for field, name in fields.items() if response.get(field)}


def summarise_laws(laws: dict[str, str], search: Search) -> dict[str, str]:
    """Summaries by law. `laws` maps each normalised law to its act, because one act is searched at a time."""
    by_act: dict[str, list[str]] = {}
    for law, act in laws.items():
        by_act.setdefault(act, []).append(law)

    summaries = {}
    for group in by_act.values():
        for batch in _batches(group, LAWS_PER_QUERY):
            fields = {f"law_{re.sub(r'[^a-z0-9]+', '_', law.lower())}_info": law for law in batch}
            summaries |= _query(search, LAW_QUERY, fields, "\n".join(f"Law: {law}" for law in batch))
    return summaries


def summarise_precedents(precedents: list[str], search: Search) -> dict[str, str]:
    summaries = {}
    for batch in _batches(list(enumerate(precedents)), PRECEDENTS_PER_QUERY):
        fields = {f"case_id_{i}_info": name for i, name in batch}
        items = "\n".join(f"Case: {name}, Associated Case ID: {i}" for i, name in batch)
        summaries |= _query(search, PRECEDENT_QUERY, fields, items)
    return summaries
