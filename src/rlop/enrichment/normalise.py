"""Rule-based merging of different spellings of the same law or precedent."""

import re

from rlop.dedup import connected_components

LAW_NAMES = {
    "crpc": "code of criminal procedure",
    "cr pc": "code of criminal procedure",
    "c r p c": "code of criminal procedure",
    "c rpc": "code of criminal procedure",
    "crp c": "code of criminal procedure",
    "code of criminal procedure crpc": "code of criminal procedure",
    "criminal procedure code": "code of criminal procedure",
    "ni act": "negotiable instruments act",
    "nia": "negotiable instruments act",
    "ipc": "indian penal code",
    "ip code": "indian penal code",
    "indian penal code": "indian penal code",
    "penal code": "indian penal code",
    "civil procedure code": "code of civil procedure",
}
LAW_NAME_PATTERN = re.compile(r"\b(" + "|".join(sorted(LAW_NAMES, key=len, reverse=True)) + r")\b")
YEAR = re.compile(r"\b(?:18[5-9]\d|19\d\d|20(?:[01]\d|2[0-5]))\b")

# Words too common in case names to show that two names refer to the same case
COMMON_WORDS = set(
    "and or the a an vs state of in on for by with to from at as between against versus v et al others orr anr arr "
    "dead deceased late lrs another ltd limited india america australia canada france germany italy japan china russia "
    "brazil nigeria egypt indonesia pakistan bangladesh nepal bhutan maldives afghanistan iran iraq syria turkey qatar "
    "kuwait bahrain oman yemen director manager secretary president chairman vice executive officer chief general "
    "administrator".split()
)


def _strip_punctuation(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9\s]", "", text)


def _provision_part(value: str | None) -> str:
    text = (value or "").strip()
    return "" if text.lower() in ("not mentioned", "none") else text


def normalise_law_name(name: str) -> str:
    name = name.strip().lower()
    if not name.startswith("o"):  # keeps names such as "Order 39, Rule 1" readable
        name = _strip_punctuation(name)
    name = LAW_NAME_PATTERN.sub(lambda match: LAW_NAMES[match.group()], name)
    return YEAR.sub("", name.removeprefix("the ").strip()).strip()


def normalise_law(name: str, provision_type: str, number: str | None, sub1: str | None, sub2: str | None) -> str:
    """For example ("The I.P.C.", "Section", "304", "B", None) becomes "indian penal code section 304.B"."""
    parts = [_provision_part(number)]
    parts += [_provision_part(re.sub(r"[^A-Za-z0-9]", "", sub or "")) for sub in (sub1, sub2)]
    provision = ".".join(part for part in parts if part)
    return " ".join(f"{normalise_law_name(name)} {_provision_part(provision_type).lower()} {provision}".split())


def normalise_precedent(name: str) -> str:
    name = YEAR.sub("", _strip_punctuation(name)).strip().lower()
    for old, new in (("and others", ""), ("and ors", ""), (" v ", " vs "), ("and another", ""), ("and arr", "")):
        name = name.replace(old, new)
    return " ".join(name.split())


def _parties(name: str) -> tuple[set[str], set[str]] | None:
    """Distinctive words in the names of the two parties."""
    if " vs " not in name:
        return None
    left, right = (
        {_strip_punctuation(word) for word in side.split() if len(word) > 2 and word not in COMMON_WORDS}
        for side in name.split(" vs ")[:2]
    )
    return left, right


def _same_case(a: tuple[set[str], set[str]], b: tuple[set[str], set[str]]) -> bool:
    """Whether the parties overlap enough, in the same or swapped order.

    The swapped check depends on which case comes first. Accepting it both ways merges many unrelated cases.
    """
    return (len(a[0] & b[0]) >= 2 and len(a[1] & b[1]) >= 1) or (len(a[0] & b[1]) >= 1 and len(a[1] & b[0]) >= 2)


def canonical_precedents(names: list[str]) -> dict[str, str]:
    """Map each normalised precedent name to the most detailed name for the same case."""
    names = list(dict.fromkeys(names))
    parties = [_parties(name) for name in names]

    # Only compare names that share a distinctive word.
    by_word: dict[str, list[int]] = {}
    for i, sides in enumerate(parties):
        for word in (sides[0] | sides[1]) if sides else ():
            by_word.setdefault(word, []).append(i)
    candidates = {(i, j) for group in by_word.values() for i in group for j in group if i < j}
    pairs = [(i, j) for i, j in sorted(candidates) if _same_case(parties[i], parties[j])]

    canonical = {name: name for name in names}
    for group in connected_components(pairs):
        best = max(group, key=lambda i: len(parties[i][0]) + len(parties[i][1]) if all(parties[i]) else 0)
        canonical.update({names[i]: names[best] for i in group})
    return canonical
