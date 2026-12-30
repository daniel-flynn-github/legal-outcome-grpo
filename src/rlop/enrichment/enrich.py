"""Combining extracted references and their summaries with the case records."""

from rlop.enrichment.normalise import canonical_precedents, normalise_law, normalise_law_name, normalise_precedent
from rlop.enrichment.summarise import Search, summarise_laws, summarise_precedents


def law_key(law: dict) -> str:
    return normalise_law(law["name"], law["provision_type"], law["number"], law["sub1"], law["sub2"])


def enrich_record(record: str, laws: list[tuple[str, str | None]], precedents: list[tuple[str, str | None]]) -> str:
    """Append (name, summary) pairs to a case record."""
    law_text = "\n".join(f"Law: {name}\nSummary: {summary}" for name, summary in laws)
    precedent_text = "\n".join(f"Precedent: {name}\nSummary: {summary}" for name, summary in precedents)
    return f"{record}\n\nRelevant Laws:\n{law_text}\n\nRelevant Precedents:\n{precedent_text}"


def enrich_records(records: list[str], references: list[dict], search: Search) -> list[str]:
    """Enrich every case record. `references[i]` holds what was extracted for `records[i]`."""
    if len(records) != len(references):
        raise ValueError(f"{len(records)} case records but {len(references)} sets of references")

    acts = {law_key(law): normalise_law_name(law["name"]) for found in references for law in found["laws"]}
    canonical = canonical_precedents([normalise_precedent(p) for found in references for p in found["precedents"]])
    law_summaries = summarise_laws(acts, search)
    precedent_summaries = summarise_precedents(sorted(set(canonical.values())), search)

    return [
        enrich_record(
            record,
            [(key, law_summaries.get(key)) for key in map(law_key, found["laws"])],
            [(p, precedent_summaries.get(canonical[normalise_precedent(p)])) for p in found["precedents"]],
        )
        for record, found in zip(records, references)
    ]
