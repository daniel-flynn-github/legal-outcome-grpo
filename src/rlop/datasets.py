"""Turning annotated judgments into case records with a known outcome.

Judgments are annotated with rhetorical roles. Only the roles that are known before the judge's analysis
go into the case record, so that the outcome is not leaked.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from rlop.dedup import connected_components, near_duplicate_pairs

SPLITS = ("train", "validation", "test")
MIN_WORDS, MAX_WORDS = 100, 3000

# Human-annotated judgments
INPUT_ROLES = ("Facts", "Arg_Pet", "RLC", "Prec Referred", "Arg Resp", "Authority")
OUTPUT_ROLES = ("Analysis", "RPC", "Issues", "Ratio", "Prec Distinguished")
EXCLUDED_ROLES = {"Prec Relied", "Prec Overruled"}
HUMAN_RESULTS = {
    "Appeal allowed": "allowed",
    "Appeals allowed": "allowed",
    "Appeal dismissed": "dismissed",
    "Appeals Dismissed": "dismissed",
    "Appeal rejected": "dismissed",
}

# Machine-annotated judgments
RECORD_ROLES = {
    "Facts": "Facts:",
    "Arg Pet": "Argument of the Petitioner:",
    "Arg Resp": "Argument Respondent:",
    "RLC": "Ruling of the Lower Court:",
}


def right_length(text: str) -> bool:
    return MIN_WORDS <= len(text.split()) <= MAX_WORDS


def as_text(value, separator: str = "\n") -> str:
    """Annotations hold either one string or a sequence of them."""
    if value is None:
        return ""
    return value if isinstance(value, str) else separator.join(map(str, value))


def prepare_human(cases: list[dict]) -> pd.DataFrame:
    """Case records from the human-annotated judgments."""
    rows = []
    for case in cases:
        target = HUMAN_RESULTS.get(str(case.get("Result", "")).strip())
        if target is None or EXCLUDED_ROLES & case.keys():
            continue
        record = "\n".join(as_text(case[role]) for role in INPUT_ROLES if role in case).strip()
        analysis = "\n".join(as_text(case[role]) for role in OUTPUT_ROLES if role in case).strip()
        if right_length(record):
            rows.append(
                {
                    "Input": record,
                    "Target": target,
                    "Date": pd.to_datetime(case["JudgmentDate"], format="%d/%m/%Y"),
                    "Combined": f"{record}\n{analysis}",
                }
            )
    df = pd.DataFrame(rows, columns=["Input", "Target", "Date", "Combined"])

    # Of two similar records from the same day, keep the longer one.
    drop = set()
    for i, j in near_duplicate_pairs(df["Input"].tolist(), ngram=10):
        if df["Date"][i] == df["Date"][j]:
            drop.add(j if len(df["Input"][i]) > len(df["Input"][j]) else i)
    return df.drop(index=list(drop)).reset_index(drop=True)


def usable_results(results: list[str | None]) -> set[str]:
    """Outcome labels that are clear-cut and occur more than twice."""
    labels = Counter(
        result.strip().lower()
        for result in results
        if result and len(result) < 100 and "appeal" in result.lower()
        if "partly" not in result.lower() and "disposed" not in result.lower()
    )
    return {
        label
        for label, count in labels.items()
        if count > 2 and any(word in label for word in ("allowed", "dismissed"))
    }


def merge_records(roles: list[dict]) -> str:
    """Build one case record from several annotations of the same case, using the longest text for each role."""
    record = ""
    for role, heading in RECORD_ROLES.items():
        texts = [text for annotation in roles if (text := as_text((annotation or {}).get(role), " ")).strip()]
        if texts:
            record += f"{heading}\n{max(texts, key=lambda text: len(text.split()))}\n"
    return record


def prepare_machine(cases: list[dict], not_duplicates: set[tuple[int, int]] = frozenset()) -> pd.DataFrame:
    """Case records from the machine-annotated judgments.

    `not_duplicates` lists pairs of rows that look alike but were found by hand to be different cases.
    """
    usable = usable_results([case["rhetoricalRoles"].get("Result") for case in cases])
    rows = []
    for case in cases:
        result = (case["rhetoricalRoles"].get("Result") or "").strip().lower()
        if result in usable and right_length(case["concatCaseRecord"]):
            rows.append(
                {
                    "Input": case["concatCaseRecord"],
                    "Target": "allowed" if "allowed" in result else "dismissed",
                    "Date": pd.to_datetime(case["JudgmentDate"], format="%Y-%m-%d"),
                    "Combined": case["fullJudgmentText"],
                    "Roles": case["rhetoricalRoles"],
                }
            )
    df = pd.DataFrame(rows, columns=["Input", "Target", "Date", "Combined", "Roles"])

    for group in connected_components(near_duplicate_pairs(df["Input"].tolist(), ngram=5) - set(not_duplicates)):
        df.loc[group[0], "Input"] = merge_records(df.loc[group, "Roles"].tolist())
        df = df.drop(index=group[1:])
    return df.drop(columns="Roles").reset_index(drop=True)


def chronological_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """80/10/10 split with the newest cases in the test set, so no case is predicted from later ones."""
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    train, validation = int(0.8 * len(df)), int(0.1 * len(df))
    parts = df.iloc[:train], df.iloc[train : train + validation], df.iloc[train + validation :]
    return {split: part.reset_index(drop=True) for split, part in zip(SPLITS, parts)}


def upsample(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Repeat cases with the rarer outcome until both outcomes are equally common."""
    largest = df["Target"].value_counts().max()
    parts = []
    for _, group in df.groupby("Target"):
        copies, remainder = divmod(largest, len(group))
        parts += [group] * copies + [group.sample(remainder, random_state=seed)]
    return pd.concat(parts, ignore_index=True)


def save_splits(splits: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for split, df in splits.items():
        df.to_json(directory / f"{split}.jsonl", orient="records", lines=True, date_format="iso", force_ascii=False)


def load_split(directory: Path, split: str) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(Path(directory) / f"{split}.jsonl"))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
