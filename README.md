# Coronary disease history across two populations

Can a model trained on Indian cardiac admissions identify US adults who report a previous coronary heart disease diagnosis? This project compares nine classification approaches using age, recorded sex, diabetes and hypertension. It evaluates the selected pipeline on an independent US survey.

**Original study finding.** Gradient boosting achieved a US sample ROC AUC of 0.7732. Its average score was 48.59%, while 3.91% reported coronary disease. The scores ranked respondents more effectively than they estimated absolute probabilities. The outcome is a history of disease, and the study provides no estimate of future events.

[Study results](docs/results.md) · [Data sources and field definitions](docs/data.md) · [Methods and model settings](docs/methods.md)

## Run locally

Use 64-bit Python 3.11. Open PowerShell in the repository root and create a virtual environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

Download the [Indian admission data](https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data) and [US NHANES CSVs](https://www.kaggle.com/datasets/cdc/national-health-and-nutrition-examination-survey). Place these three files under the repository root.

```text
data/
  training_india/HDHI Admission data.csv
  external_validation_usa/demographic.csv
  external_validation_usa/questionnaire.csv
```

Run each command after the preceding stage succeeds.

```powershell
.\.venv\Scripts\python.exe clean_data.py
.\.venv\Scripts\python.exe train_india.py
.\.venv\Scripts\python.exe validate_usa.py
```

On Linux or macOS, create the environment with `python3.11 -m venv .venv` and use `.venv/bin/python` for the remaining commands.

| Stage | What to check under `three_stage_results/` |
|---|---|
| 1. Prepare Indian admissions | Review `01_clean/audit.json` and `split_counts.csv` for exclusions and patient counts. |
| 2. Train and compare | Read `02_train/lock.json` for the chosen model and cutoff, then `internal_comparison.csv` for held-out performance. |
| 3. Validate in the US | Compare sample and weighted estimates in `03_external/external_metrics.csv`. Check `calibration.csv` for overprediction by score band. |

Keep the data, trained models and row-level predictions local. The repository includes aggregate findings from the original study. A fresh run selects its own model and threshold.

**Declaration of AI-Assisted Research and Manuscript Preparation**

The author used ChatGPT (OpenAI) to support selected aspects of code development, debugging. All AI-assisted code were independently reviewed, tested, and validated by the authors.

**References**
1. Bollepalli SC, Sahani AK, Aslam N, Mohan B, Kulkarni K, Goyal A, et al. An optimized machine learning model accurately predicts in-hospital outcomes at admission to a cardiac unit. Diagnostics (Basel). 2022;12(2):241. doi:10.3390/diagnostics12020241
2. Sahani AK. Hospital Admissions Data: two-year hospital admissions and discharge data from Hero DMC Heart Institute [dataset]. Kaggle; [cited 2026 Dec 2]. Available from: https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data
3. Centers for Disease Control and Prevention. National Health and Nutrition Examination Survey, 2013–2014 [dataset]. Kaggle; [cited 2026 Dec 2]. Available from: https://www.kaggle.com/datasets/cdc/national-health-and-nutrition-examination-survey
4. Debray TPA, Vergouwe Y, Koffijberg H, Nieboer D, Steyerberg EW, Moons KGM. A new framework to enhance the interpretation of external validation studies of clinical prediction models. J Clin Epidemiol. 2015;68(3):279–89.
5. Steyerberg EW, Vergouwe Y. Towards better clinical prediction models: seven steps for development and an ABCD for validation. Eur Heart J. 2014;35(29):1925–31.
6. Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.
7. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17:230.

