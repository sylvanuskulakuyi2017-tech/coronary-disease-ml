"""Group 1. Build the adult Indian baseline cohort and a patient-level split."""
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parent / "data"
RUN = DATA.parent / "three_stage_results"
FEATURES = ["AGE", "GENDER", "DM", "HTN"]


def paths(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    return parser.parse_args()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header(value):
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def dates(value, formats):
    found = set()
    for fmt in formats:
        try:
            found.add(datetime.strptime(value, fmt).date())
        except ValueError:
            continue
    return found


def resolve_date(raw, month):
    raw = raw.strip().replace("-", "/")
    possible = dates(raw, ["%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"])
    if len(possible) == 1:
        return possible.pop(), "one date"
    month = month.strip().replace("-", "/")
    recorded = dates(month, ["%b/%y", "%b/%Y", "%B/%Y", "%B/%y", "%m/%Y",
                             "%Y/%m", "%b %Y", "%B %Y", "%b %y", "%B %y", "%y/%b", "%Y/%b", "%Y/%m/%d",
                             "%m/%d/%Y", "%d/%m/%Y", "%m/%y"])
    periods = {(d.year, d.month) for d in recorded}
    matches = [d for d in possible if (d.year, d.month) in periods]
    if len(matches) == 1:
        return matches[0], "resolved by recorded month"
    raise ValueError(f"Review admission date {raw!r} and recorded month {month!r}.")


def main():
    args = paths(__doc__)
    out = args.run_dir / "01_clean"
    if out.exists():
        raise FileExistsError(f"{out} exists. Choose a fresh --run-dir for a new run.")
    source = args.data_dir / "training_india" / "HDHI Admission data.csv"
    try:
        raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="latin-1")
    raw.columns = [header(c) for c in raw.columns]
    if raw.columns.duplicated().any():
        raise ValueError("Column names are ambiguous after punctuation is removed.")
    for col in raw:
        raw[col] = raw[col].str.strip()
    id_candidates = [c for c in ("MRDNO", "MRD", "PATIENTID", "MRDNUMBER", "PATIENTIDENTIFIER") if c in raw]
    if len(id_candidates) != 1:
        raise ValueError(f"Cannot identify a unique patient ID. Columns: {raw.columns.tolist()}")
    raw = raw.rename(columns={id_candidates[0]: "patient_id"})
    rows = raw.drop(columns="SNO", errors="ignore").drop_duplicates().copy()
    if rows.patient_id.eq("").any():
        raise ValueError("Blank patient ID. Review before splitting.")
    rows["AGE"] = pd.to_numeric(rows.AGE.replace("", pd.NA), errors="raise")
    if (~rows.AGE.dropna().between(0, 120)).any():
        raise ValueError("Review ages outside 0–120.")
    adult = rows.loc[rows.AGE.ge(20)].copy()
    adult["GENDER"] = adult.GENDER.str.upper().replace("", pd.NA)
    if not adult.GENDER.dropna().isin(["F", "M"]).all():
        raise ValueError("Unexpected GENDER code.")
    for col in ["DM", "HTN", "CAD"]:
        adult[col] = pd.to_numeric(adult[col].replace("", pd.NA), errors="raise")
        if not adult[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Unexpected code in {col}.")
    parsed = [resolve_date(d, m) for d, m in zip(adult.DOA, adult.MONTHYEAR)]
    adult["date"] = [p[0] for p in parsed]
    earliest = adult.groupby("patient_id").date.transform("min")
    tied = adult.loc[adult.date.eq(earliest)].copy()
    fields = FEATURES + ["CAD"]
    disagree = tied.groupby("patient_id")[fields].nunique(dropna=False).gt(1).any(axis=1)
    tied["conflict"] = tied.patient_id.map(disagree)
    tied["missing_baseline"] = tied[fields].isna().any(axis=1)
    exclude = tied.groupby("patient_id")[["conflict", "missing_baseline"]].transform("any").any(axis=1)
    retained = tied.loc[~exclude].drop_duplicates("patient_id").sort_values("patient_id")
    cohort = retained[["patient_id", "date", *fields]].copy()
    train, valid = train_test_split(cohort.index, test_size=max(1, len(cohort) // 5),
                                   stratify=cohort.CAD, random_state=42)
    cohort["split"] = "train"
    cohort.loc[valid, "split"] = "internal_validation"
    assert cohort.patient_id.is_unique and len(train) + len(valid) == len(cohort)
    audit = {"admissions": len(raw), "duplicate_copies_removed": len(raw)-len(rows),
             "missing_age": int(rows.AGE.isna().sum()), "age_below_20": int(rows.AGE.lt(20).sum()),
             "eligible_admissions": len(adult), "eligible_patients": adult.patient_id.nunique(),
             "date_resolution": dict(Counter(p[1] for p in parsed)),
             "baseline_patients_excluded": tied.loc[exclude, "patient_id"].nunique(),
             "baseline_patients_retained": len(cohort), "source_sha256": digest(source)}
    out.mkdir(parents=True)
    tied.loc[exclude, ["patient_id", "date", *fields, "conflict", "missing_baseline"]].to_csv(out/"review.csv", index=False)
    cohort.to_csv(out/"india.csv", index=False)
    audit["cohort_sha256"] = digest(out/"india.csv")
    counts = pd.crosstab(cohort.split, cohort.CAD)
    counts.to_csv(out/"split_counts.csv")
    (out/"audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2), counts, out, sep="\n")


if __name__ == "__main__":
    main()
