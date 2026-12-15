"""Group 3. Build the independent US cohort, then evaluate the frozen Indian pipeline."""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from scipy.stats import t
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from clean_data import FEATURES, digest, paths

SURVEY = ["WTINT2YR", "SDMVSTRA", "SDMVPSU"]
YES_NO = {1: 1, 2: 0}
GENDER = {1: "M", 2: "F"}
QUESTION_CODES = {"MCQ160C": [1, 2, 7, 9], "DIQ010": [1, 2, 3, 7, 9], "BPQ020": [1, 2, 7, 9]}
MISSING = {"", ".", "NA", "N/A", "NAN", "NULL", "<NA>"}
def whole_numbers(series, column):
    text = series.astype("string").str.strip()
    text = text.mask(text.str.upper().isin(MISSING))
    nums = pd.to_numeric(text, errors="coerce")
    bad = text.notna() & (nums.isna() | nums.mod(1).ne(0))
    if bad.any():
        raise ValueError(f"{column} contains {int(bad.sum())} non-integer or non-numeric entries. Inspect that column.")
    return nums.astype("Int64")


def read_survey_file(path, required, optional=()):
    wanted = set(required) | set(optional)
    options = dict(usecols=lambda c: str(c).strip().upper() in wanted, dtype="string", keep_default_na=False)
    try:
        data = pd.read_csv(path, encoding="utf-8-sig", **options)
    except UnicodeDecodeError:
        data = pd.read_csv(path, encoding="latin-1", **options)
    data.columns = data.columns.str.strip().str.upper()
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}. Check the selected file.")
    for col in required:
        data[col] = whole_numbers(data[col], col)
    ids = data["SEQN"]
    if ids.isna().any() or ids.le(0).any() or ids.duplicated().any():
        raise ValueError(f"{path.name} has missing, nonpositive or repeated SEQN values. A one-to-one join requires unique IDs.")
    return data


def check_codes(series, allowed, column):
    bad = series.notna() & ~series.isin(allowed)
    if bad.any():
        counts = series.loc[bad].value_counts().to_dict()
        raise ValueError(f"Unexpected {column} codes and counts: {counts}. Inspect the source before mapping them.")


def prepare_cohort(demo, answers):
    check_codes(demo["RIDAGEYR"], range(81), "RIDAGEYR")
    check_codes(demo["RIAGENDR"], GENDER, "RIAGENDR")
    for col, codes in QUESTION_CODES.items():
        check_codes(answers[col], codes, col)
    review = []
    if "SDDSRVYR" in demo:
        cycle = whole_numbers(demo["SDDSRVYR"], "SDDSRVYR")
        check_codes(cycle, [8], "SDDSRVYR (2013-14 is cycle 8)")
        if cycle.isna().any():
            review.append(f"Survey cycle missing for {int(cycle.isna().sum()):,} demographic rows.")
    else:
        review.append("SDDSRVYR missing from the extract. Verify the 2013-14 cycle from the source.")

    joined = demo.merge(answers, on="SEQN", how="outer", indicator=True, validate="one_to_one")
    base = joined.loc[joined["_merge"].ne("right_only")]
    only_demo = int(joined["_merge"].eq("left_only").sum())
    only_question = int(joined["_merge"].eq("right_only").sum())
    if only_question:
        review.append(f"{only_question:,} questionnaire respondents have no demographic record.")
    adults = base.loc[base["RIDAGEYR"].ge(20).fillna(False)]
    matched = adults.loc[adults["_merge"].eq("both")].copy()
    if len(adults) != len(matched):
        review.append(f"{len(adults) - len(matched):,} adults have no questionnaire match.")

    matched["AGE"] = matched["RIDAGEYR"]       # NHANES 80 already denotes 80+.
    matched["GENDER"] = matched["RIAGENDR"].map(GENDER)
    for target, raw in {"CAD": "MCQ160C", "DM": "DIQ010", "HTN": "BPQ020"}.items():
        matched[target] = matched[raw].map(YES_NO).astype("Int64")
    labeled = matched.loc[matched["CAD"].notna()]
    design = [col for col in SURVEY if col in demo]
    cohort = labeled.dropna(subset=FEATURES)[["SEQN", *FEATURES, "CAD", *design]].copy()
    cohort = cohort.sort_values("SEQN").reset_index(drop=True)

    stages = [("All demographics respondents", len(demo)),
              ("Age available", int(base["RIDAGEYR"].notna().sum())),
              ("Age 20 or older", len(adults)),
              ("Adults matched to questionnaire", len(matched)),
              ("Matched adults with a yes/no CHD response", len(labeled)),
              ("Known outcome and all four inputs", len(cohort))]
    flow = pd.DataFrame(stages, columns=["stage", "remaining"])
    flow["removed_at_stage"] = (-flow["remaining"].diff()).fillna(0).astype(int)

    counts = []
    for scope, population in (("matched adults", matched), ("known-outcome adults", labeled)):
        for col in ["RIAGENDR", *QUESTION_CODES]:
            frequencies = population[col].value_counts(dropna=False)
            for code, n in frequencies.items():
                counts.append({"population": scope, "variable": col,
                               "raw_code": "blank" if pd.isna(code) else str(int(code)), "count": int(n)})
    class_rows = []
    for value, desc in [(0, "No"), (1, "Yes")]:
        before = int(labeled["CAD"].eq(value).sum())
        after = int(cohort["CAD"].eq(value).sum())
        class_rows.append({"CAD": value, "CHD_response": desc, "before_input_exclusions": before,
                           "excluded_for_inputs": before - after, "in_final_cohort": after})
    classes = pd.DataFrame(class_rows)
    published_counts = {1: 232, 2: 5519, 9: 18}
    raw_target = matched["MCQ160C"]
    observed = {code: int(raw_target.eq(code).sum()) for code in published_counts}
    if observed != published_counts or len(demo) != 10175:
        review.append("Counts differ from the full CDC release. Check for a subset, cycle mismatch or incomplete join.")
    if cohort["CAD"].nunique() != 2:
        review.append("The complete cohort does not contain both outcome classes.")

    summary = [
        f"Demographic rows: {len(demo):,} | Questionnaire rows: {len(answers):,}",
        f"Unmatched ID counts across all ages: demographics only {only_demo:,}, questionnaire only {only_question:,}",
        f"Adults with a raw CHD response: yes {observed[1]:,}, no {observed[2]:,}, don't know {observed[9]:,}",
        "Full-cycle CDC reference before predictor exclusions: yes 232, no 5,519, don't know 18.",
        f"Unknown input counts among {len(labeled):,} adults with a known outcome (may overlap):",
        *[f"  {col}: {int(labeled[col].isna().sum()):,}" for col in FEATURES],
        f"  Of unknown DM entries, DIQ010=3 (borderline): {int(labeled['DIQ010'].eq(3).sum()):,}",
        f"Retained age 80+ respondents: {int(cohort['AGE'].eq(80).sum()):,}",
        f"Survey design columns carried forward: {', '.join(design) or 'none'}",
    ]
    if len(cohort):
        summary.append(f"Unweighted proportion reporting CHD in the complete cohort: {cohort['CAD'].mean():.2%}")
    return cohort, flow, pd.DataFrame(counts, columns=["population", "variable", "raw_code", "count"]), classes, summary, review


def divide(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def evaluate(y, p, called, weight):
    # The observed-sample analysis gives every person weight 1. Replicates reuse
    # the stored scores and modify only the survey weights.
    tp = weight[(y == 1) & called].sum()
    tn = weight[(y == 0) & ~called].sum()
    fp = weight[(y == 0) & called].sum()
    fn = weight[(y == 1) & ~called].sum()
    total = weight.sum()
    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    prevalence = divide(tp + fn, total)
    mean_score = divide(np.dot(weight, p), total)
    has_both = (tp + fn > 0) and (tn + fp > 0)
    return pd.Series({
        "Balanced accuracy": (sensitivity + specificity) / 2,
        "Sensitivity": sensitivity, "Specificity": specificity,
        "Precision (PPV)": divide(tp, tp + fp), "NPV": divide(tn, tn + fn),
        "Accuracy": divide(tp + tn, total), "F1": divide(2 * tp, 2 * tp + fp + fn),
        "ROC AUC": roc_auc_score(y, p, sample_weight=weight) if has_both else np.nan,
        "Average precision": average_precision_score(y, p, sample_weight=weight) if has_both else np.nan,
        "Brier score": divide(np.dot(weight, (p - y) ** 2), total),
        "Log loss": log_loss(y, p, labels=[0, 1], sample_weight=weight) if total > 0 else np.nan,
        "Observed CHD proportion": prevalence, "Mean predicted probability": mean_score,
        "Predicted minus observed": mean_score - prevalence,
        "Classified positive proportion": divide(tp + fp, total),
    }, dtype=float)


def survey_results(cohort, groups, y, p, called):
    weight = cohort["WTINT2YR"].to_numpy(dtype=float)
    strata = cohort["SDMVSTRA"].to_numpy()
    psu = cohort["SDMVPSU"].to_numpy()
    observed = evaluate(y, p, called, np.ones(len(y)))
    weighted = evaluate(y, p, called, weight)
    sums_of_squares = pd.Series(0.0, index=weighted.index)

    # A full-design stratum with m PSUs contributes m delete-one replicates.
    # Out-of-domain respondents have zero contribution to the study statistics.
    for stratum, units in groups.groupby("SDMVSTRA")["SDMVPSU"]:
        m = len(units)
        in_stratum = strata == stratum
        for unit in units:
            replicate = weight.copy()
            replicate[in_stratum] *= m / (m - 1)
            replicate[in_stratum & (psu == unit)] = 0
            difference = evaluate(y, p, called, replicate) - weighted
            sums_of_squares += (m - 1) / m * difference.pow(2)

    # Use the degrees of freedom of the relevant domain for conditional rates.
    domains = {"Sensitivity": y == 1, "Specificity": y == 0, "Precision (PPV)": called,
               "NPV": ~called, "F1": (y == 1) | called}
    pairs = cohort[["SDMVSTRA", "SDMVPSU"]]
    table = pd.DataFrame({"sample": observed, "survey_weighted": weighted, "survey_se": np.sqrt(sums_of_squares)})
    for measure, estimate in weighted.items():
        represented = pairs.loc[domains.get(measure, np.ones(len(y), dtype=bool))].drop_duplicates()
        df = len(represented) - represented["SDMVSTRA"].nunique()
        se = table.at[measure, "survey_se"]
        low = high = np.nan
        if df > 0 and np.isfinite(estimate) and np.isfinite(se):
            radius = float(t.ppf(0.975, df)) * se
            if measure == "Predicted minus observed":
                low, high = max(-1, estimate - radius), min(1, estimate + radius)
            elif measure == "Log loss":
                low, high = max(0, estimate - radius), estimate + radius
            elif 0 < estimate < 1:
                half_width = radius / (estimate * (1 - estimate))
                low, high = expit(logit(estimate) + np.array([-half_width, half_width]))
        table.loc[measure, ["survey_df", "survey_95_low", "survey_95_high"]] = [df, low, high]
    table["survey_df"] = table["survey_df"].astype(int)
    table.index.name = "metric"
    return table


def calibration_bins(y, p, weights):
    # Fixed boundaries are independent of the US outcomes and probabilities.
    band = np.searchsorted([0.2, 0.4, 0.6, 0.8], p, side="right")
    labels = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
    rows = []
    for index, label in enumerate(labels):
        mask = band == index
        w = weights[mask]
        rows.append({"probability_band": label, "respondents": int(mask.sum()), "reported_CHD": int(y[mask].sum()),
                     "sample_mean_score": divide(p[mask].sum(), mask.sum()),
                     "sample_observed_proportion": divide(y[mask].sum(), mask.sum()),
                     "weighted_mean_score": divide(np.dot(w, p[mask]), w.sum()),
                     "weighted_observed_proportion": divide(np.dot(w, y[mask]), w.sum())})
    return pd.DataFrame(rows)


def main():
    args = paths(__doc__)
    train = args.run_dir / "02_train"
    out = args.run_dir / "03_external"
    if out.exists():
        raise FileExistsError(f"{out} exists. Choose a fresh run directory for a new analysis.")
    lock = json.loads((train/"lock.json").read_text())
    model_path = train/"primary.joblib"
    if lock["model_sha256"] != digest(model_path) or lock["sklearn"] != sklearn.__version__:
        raise ValueError("Check the stored model and scikit-learn version against the training lock.")
    folder = args.data_dir / "external_validation_usa"
    dp, qp = folder/"demographic.csv", folder/"questionnaire.csv"
    demo = read_survey_file(dp, ["SEQN", "RIDAGEYR", "RIAGENDR"], ["SDDSRVYR", *SURVEY])
    answers = read_survey_file(qp, ["SEQN", *QUESTION_CODES])
    cohort, flow, codes, classes, summary, review = prepare_cohort(demo, answers)
    if cohort.CAD.nunique() != 2:
        raise ValueError("External evaluation requires both outcome classes.")
    model = joblib.load(model_path)
    if list(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model inputs or class order.")
    p = model.predict_proba(cohort[FEATURES])[:, 1]
    y = cohort.CAD.to_numpy(dtype=int)
    called = p >= lock["cutoff"]
    weights = np.ones(len(y))
    if set(SURVEY).issubset(demo.columns):
        design = demo[SURVEY].apply(pd.to_numeric, errors="raise")
        design_values = design.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(design_values).all() or (design["WTINT2YR"] <= 0).any():
            raise ValueError("Inspect missing or invalid survey design information.")
        cohort[SURVEY] = cohort[SURVEY].apply(pd.to_numeric, errors="raise")
        groups = design[["SDMVSTRA", "SDMVPSU"]].drop_duplicates()
        if groups.groupby("SDMVSTRA").size().lt(2).any():
            raise ValueError("Survey variance requires at least two PSUs per stratum in the full design.")
        weights = cohort.WTINT2YR.to_numpy(float)
        metrics = survey_results(cohort, groups, y, p, called)
        bands = calibration_bins(y, p, weights)
    else:
        review.append("Incomplete survey design fields. Only unweighted results are available.")
        metrics = evaluate(y, p, called, weights).to_frame("sample")
        bands = calibration_bins(y, p, weights).drop(columns=["weighted_mean_score", "weighted_observed_proportion"])
    out.mkdir(parents=True)
    cohort.assign(score=p, classified_positive=called.astype(int)).to_csv(out/"us_predictions.csv", index=False)
    for name, table in [("cohort_flow", flow), ("raw_codes", codes), ("outcome_counts", classes),
                        ("calibration", bands)]:
        table.to_csv(out/f"{name}.csv", index=False)
    metrics.to_csv(out/"external_metrics.csv", index_label="metric")
    confusion = pd.crosstab(pd.Series(y, name="reported_CHD"), pd.Series(called.astype(int), name="classified"))
    confusion.reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_csv(out/"confusion.csv")
    record = dict(primary=lock["primary"], cutoff=lock["cutoff"], lock_sha256=digest(train/"lock.json"),
                  model_sha256=digest(model_path), demographics_sha256=digest(dp),
                  questionnaire_sha256=digest(qp), notes=review, cohort_summary=summary)
    (out/"external_run.json").write_text(json.dumps(record, indent=2))
    print("\n".join([*summary, *review]), flow.to_string(index=False), sep="\n")
    print("Frozen primary:", lock["primary"], "cutoff:", lock["cutoff"])
    print(metrics.round(4).to_string(), out, sep="\n")


if __name__ == "__main__":
    main()
