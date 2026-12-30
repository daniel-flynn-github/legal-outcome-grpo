import pandas as pd

from rlop.datasets import chronological_split, load_split, merge_records, prepare_human, prepare_machine, save_splits
from rlop.datasets import upsample as upsample_cases
from rlop.dedup import connected_components


def words(prefix, count=150):
    return " ".join(f"{prefix}{i}" for i in range(count))


def human_case(facts, result="Appeal allowed", date="01/02/2020", **roles):
    return {"Facts": [facts], "Analysis": ["SECRET"], "Result": result, "JudgmentDate": date, **roles}


def test_prepare_human_filters_cases_and_hides_the_analysis():
    df = prepare_human(
        [
            human_case(words("a"), RLC=["lower court"]),
            human_case(words("b"), result="Appeal rejected"),
            human_case(words("c"), result="Appeal partly allowed"),
            human_case(words("d", 50)),
            human_case(words("e"), **{"Prec Relied": ["x"]}),
        ]
    )
    assert df["Target"].tolist() == ["allowed", "dismissed"]
    assert df["Input"][0].endswith("\nlower court")
    assert not df["Input"].str.contains("SECRET").any()
    assert df["Combined"].str.endswith("SECRET").all()


def test_prepare_human_only_drops_duplicates_from_the_same_day():
    shorter, longer = words("a"), words("a", 160)
    same_day = prepare_human([human_case(shorter), human_case(longer)])
    assert same_day["Input"].tolist() == [longer]
    assert len(prepare_human([human_case(shorter), human_case(longer, date="02/02/2020")])) == 2


def machine_case(text, result="Appeal dismissed", date="2020-01-01", **roles):
    return {
        "rhetoricalRoles": {"Result": result, "Facts": [text], **roles},
        "concatCaseRecord": text,
        "fullJudgmentText": text,
        "JudgmentDate": date,
    }


def test_prepare_machine_merges_duplicates():
    cases = [
        machine_case(words("a")),
        machine_case(words("a", 160), RLC=["lower court"]),
        machine_case(words("b")),
        machine_case(words("c"), result="Appeal allowed"),  # too rare a label
    ]
    df = prepare_machine(cases)
    assert len(df) == 2
    assert df["Input"][0] == f"Facts:\n{words('a', 160)}\nRuling of the Lower Court:\nlower court\n"
    assert len(prepare_machine(cases, not_duplicates={(0, 1)})) == 3


def test_merge_records_skips_missing_roles():
    assert merge_records([{"Facts": None}, None, {"RLC": ["x"]}]) == "Ruling of the Lower Court:\nx\n"


def test_split_is_chronological_and_survives_saving(tmp_path):
    dates = pd.date_range("2020-01-01", periods=20)[::-1]
    df = pd.DataFrame({"Input": "₹ x", "Target": "allowed", "Date": dates})
    splits = chronological_split(df)
    assert [len(part) for part in splits.values()] == [16, 2, 2]
    assert splits["train"]["Date"].max() < splits["validation"]["Date"].min() < splits["test"]["Date"].min()
    save_splits(splits, tmp_path)
    assert load_split(tmp_path, "test")["Input"].tolist() == ["₹ x"] * 2


def test_upsample_balances_outcomes():
    df = pd.DataFrame({"Input": range(9), "Target": ["allowed"] * 2 + ["dismissed"] * 7})
    balanced = upsample_cases(df, seed=0)
    assert balanced["Target"].value_counts().to_dict() == {"allowed": 7, "dismissed": 7}
    assert set(balanced["Input"]) == set(range(9))


def test_connected_components():
    assert connected_components([(1, 2), (5, 4), (2, 3)]) == [[1, 2, 3], [4, 5]]
