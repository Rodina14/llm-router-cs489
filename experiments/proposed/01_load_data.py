from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/prepared"

def is_mc(question):
    return bool(
        re.search(r"\bA\)\s", question)
        and re.search(r"\bD\)\s", question)
    )

def load_data(split, expected_size):

    df = pd.read_csv(
        DATA / f"{split}.csv",
        dtype={"sample_id": str},
        keep_default_na=False
    )

    required = {
        "sample_id",
        "question",
        "task",
        "label",
        "correctness_small",
        "correctness_large",
        "latency_seconds_small",
        "latency_seconds_large"
    }

    assert required.issubset(df.columns)
    assert len(df) == expected_size
    assert df.sample_id.is_unique
    assert df.question.str.strip().ne("").all()

    for col in [
        "label",
        "correctness_small",
        "correctness_large"
    ]:
        assert df[col].isin([0, 1]).all()

    for col in [
        "latency_seconds_small",
        "latency_seconds_large"
    ]:
        assert np.isfinite(df[col]).all()
        assert df[col].ge(0).all()

    expected_labels = (
        (df.correctness_small == 0)
        & (df.correctness_large == 1)
    ).astype(int)

    assert df.label.eq(expected_labels).all()

    mc = df.question.map(is_mc)

    print(f"\n===== {split.upper()} =====")
    print("Total samples:", len(df))
    print("Multiple choice:", mc.sum())
    print("Non-multiple-choice:", (~mc).sum())

    print("\nTask distribution:")
    print(df.task.value_counts())

    print("\nFormat distribution:")
    print(pd.crosstab(df.task, mc))

    return df


train = load_data("train", 900)
validation = load_data("validation", 300)
test = load_data("test", 300)

for a, b in [
    (train, validation),
    (train, test),
    (validation, test)
]:
    assert set(a.sample_id).isdisjoint(b.sample_id)
    assert set(a.question).isdisjoint(b.question)

print("\nAll dataset validation checks passed.")
print("No exact question or sample ID overlap.")
