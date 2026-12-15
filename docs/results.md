# What transferred from India to the US?

The original study selected gradient boosting using Indian training data. At a cutoff of 0.66 it identified 178 of the 218 US respondents reporting coronary heart disease. Only 8.91% of respondents classified positive reported that history.

## Study cohorts

The Indian file contained 15,757 admissions. Removing 882 duplicate copies and 79 admissions below age 20 left 14,796 admissions from 12,170 patients. Conflicting earliest-day records excluded 81 patients. The split assigned 9,672 patients to training and 2,417 to internal validation.

In NHANES, 5,769 respondents were at least 20 years old. Of these, 5,751 gave a yes/no response and 5,570 also had complete predictors. The final cohort included 218 yes and 5,352 no responses.

## Original validation results

| Metric | India internal | US sample | US survey-weighted | Weighted 95% CI |
|---|---:|---:|---:|---:|
| Balanced accuracy | 66.76% | 73.82% | 71.95% | 69.43–74.33% |
| Sensitivity | 66.81% | 81.65% | 75.58% | 70.61–79.96% |
| Specificity | 66.71% | 65.99% | 68.31% | 65.72–70.79% |
| ROC AUC | 0.7172 | 0.7732 | 0.7681 | 0.7367–0.7968 |
| Brier score | 0.1921 | 0.2920 | 0.2818 | 0.2684–0.2957 |

The US columns use the same predictions. Survey weighting changes each respondent’s contribution to the estimates. The weighted mean score was 47.22%, compared with a weighted reported prevalence of 3.49%.

## Calibration in the US sample

| Score band | Respondents | Reported CHD | Mean score | Observed frequency |
|---|---:|---:|---:|---:|
| 0 to <0.2 | 1,307 | 4 | 11.82% | 0.31% |
| 0.2 to <0.4 | 832 | 2 | 28.27% | 0.24% |
| 0.4 to <0.6 | 1,113 | 21 | 49.30% | 1.89% |
| 0.6 to <0.8 | 1,409 | 112 | 71.50% | 7.95% |
| 0.8 to 1 | 909 | 79 | 83.71% | 8.69% |

The model overestimated disease frequency in every band. Recruitment, disease prevalence and outcome measurement differed between the cardiac unit and the community survey. The comparison cannot isolate the effect of any one difference.

These figures summarize the original project report and accompanying results. The three-script implementation runs a fresh split and search. Use the generated files for claims about a new run.
