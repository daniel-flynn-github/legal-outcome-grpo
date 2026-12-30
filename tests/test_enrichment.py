import json

import pytest

from rlop.enrichment.enrich import enrich_records
from rlop.enrichment.extract import parse
from rlop.enrichment.normalise import canonical_precedents, normalise_law, normalise_precedent


@pytest.mark.parametrize(
    "law, expected",
    [
        (("The Indian Penal Code, 1860", "Section", "302", "None", "None"), "indian penal code section 302"),
        (("I.P.C.", "Section", "304", "B", None), "indian penal code section 304.B"),
        (("Cr.P.C.", "Section", "482", "(1)", "(a)"), "code of criminal procedure section 482.1.a"),
        (("NI Act", "Not Mentioned", "138", None, None), "negotiable instruments act 138"),
    ],
)
def test_normalise_law(law, expected):
    assert normalise_law(*law) == expected


def test_spellings_of_a_precedent_share_the_most_detailed_name():
    names = [normalise_precedent(n) for n in ("Ram Kumar Singh v. Mohan Lal (1999)", "Kumar Singh vs. Mohan", "A v B")]
    canonical = canonical_precedents(names)
    assert canonical[names[1]] == canonical[names[0]] == names[0] == "ram kumar singh vs mohan lal"
    assert canonical["a vs b"] == "a vs b"


def reference(number, precedents=()):
    law = {
        "law_name": "IPC",
        "law_date": "1860",
        "law_provision": {"type_of_provision": "Section", "provision_number": number},
    }
    return json.dumps(
        {"laws": [law], "precedents": [{"precedent_name": name, "precedent_date": "1999"} for name in precedents]}
    )


def test_a_case_whose_extraction_failed_does_not_shift_the_others():
    calls = []

    def search(query, schema):
        calls.append(query)
        return {field: f"about {field}" for field in schema["properties"]}

    references = [parse(reference(302)), parse('{"laws": [{"law_na'), parse(reference(304, ["X v Y", "None"]))]
    first, failed, last = enrich_records(["one", "two", "three"], references, search)

    assert first.startswith("one\n\nRelevant Laws:\nLaw: indian penal code section 302\nSummary: about law_")
    assert failed == "two\n\nRelevant Laws:\n\n\nRelevant Precedents:\n"
    assert "section 304" in last and last.endswith("Precedent: X v Y\nSummary: about case_id_0_info")
    assert len(calls) == 2  # both sections of the same act go in one query


def test_whole_acts_are_not_looked_up():
    assert parse(reference(None))["laws"] == parse(reference(0))["laws"] == []


def test_misaligned_references_are_rejected():
    with pytest.raises(ValueError):
        enrich_records(["one", "two"], [parse(reference(1))], search=None)
