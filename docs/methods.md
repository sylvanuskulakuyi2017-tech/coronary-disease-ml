# Methods and model selection

## 1. Clean the Indian data and make a patient split


Drop duplicate admissions ignoring the serial number. Restrict to adults aged 20 or older. For ambiguous day/month order, use the companion month-year field. Take the earliest eligible admission per patient. Retain agreeing earliest-day ties once. Save patients with missing baseline inputs/outcome or conflicting ties for review. Never substitute a later admission. Stratify by recorded prior CAD and use seed 42 to allocate one fifth of patients (rounded down) to internal validation.

Inspect 01_clean/audit.json and split_counts.csv first. The historical audit reported 882 duplicate copies removed, 81 patients excluded for unresolved ties and 12,089 retained. These counts are useful checkpoints. The scripts compute them from the files supplied.

## 2. Train and select on Indian patients


Age (capped at 80 and standardized), recorded gender (M indicator), diabetes and hypertension enter each pipeline. Scaling is learned separately inside each training fold. Patient ID, dates, split assignment and CAD are excluded from the input matrix.

Five outer stratified folds compare nine families. Inside each outer training partition, three inner folds generate predictions for every candidate setting. Lowest pooled inner log loss selects settings. Within each candidate, the cutoff maximizes inner balanced accuracy on 0.01 through 0.99. Cutoff ties favor proximity to 0.50, then the lower value. The prevalence benchmark always uses 0.50. The primary family has the highest mean outer balanced accuracy. A tie favors lower full-training inner log loss, then declaration order. The final fit uses all Indian training patients. Only after the model and cutoff are saved does the script score the Indian internal-validation patients.

| Family | Candidates compared |
|---|---|
| Prevalence | Training proportion for every patient |
| Original logistic | L2, L-BFGS, C=1 |
| Unpenalized logistic | SAGA, no penalty |
| L1 and L2 logistic | SAGA, C=0.1, 1, 10 for each penalty |
| Elastic net logistic | Same C grid, L1 ratios 0.25 and 0.75 |
| Decision tree | Depth 3 or 6, minimum leaf size 40 or 100 |
| Random forest | 150 trees, depth 4 or 6, minimum leaf size 10 or 40 |
| Gradient boosting | 75 or 100 stages, depth 1 or 2, learning rate 0.05 or 0.1, minimum leaf size 40 |

L1 can shrink coefficients to zero. L2 shrinks their magnitude. Elastic net combines the two. Smaller C means stronger regularization. The decision cutoff is a separate choice controlling when a predicted probability becomes a positive classification.

Inspect 02_train/outer_validation.csv for fold results and training_search.csv for every setting tried. internal_comparison.csv compares held-out results and includes the original logistic model at its default cutoff. lock.json records the winner, cutoff, settings and fingerprint of primary.joblib. fit_warnings.txt records fitting warnings. The forest and nested search can take some time on a CPU.

## 3. Validate on the US sample


The intended US extract is NHANES 2013–2014. This script joins unique SEQN identifiers, keeps adults aged 20+, maps gender, diabetes (DIQ010) and hypertension (BPQ020), and requires a yes/no answer to the coronary heart disease question (MCQ160C). Borderline diabetes, unknown, refused or missing responses for required fields are excluded. The Indian outcome is recorded prior CAD. The US outcome is a reported prior CHD diagnosis. These differ in ascertainment, and neither measures future disease onset.

The saved model and cutoff score the US respondents without fitting or tuning. Inspect 03_external/cohort_flow.csv and outcome_counts.csv for exclusions, external_metrics.csv for performance, confusion.csv for actual counts, and calibration.csv for mean predicted probabilities versus observed proportions within five fixed bands. The external_run.json file links the run to its model and inputs. With all three survey design fields present, the metrics include interview-weighted estimates and stratified delete-one-PSU jackknife intervals, using strata and PSUs from the full demographic file. With incomplete design columns the program reports descriptive sample results only.

Read sensitivity alongside specificity. Balanced accuracy averages those two rates. ROC AUC describes ranking across thresholds. Precision gives the fraction reporting CHD among respondents classified positive. Comparing a band's observed proportion with its mean score tells you whether probabilities transfer, even when ranking is good.
