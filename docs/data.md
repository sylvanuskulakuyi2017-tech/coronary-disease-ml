# Data sources and field definitions

Download and extract the CSV releases linked below. The project uses three files. Each source has its own terms of use.

- **India** · Hero DMC Heart Institute, Ludhiana, 2017–2019. Use `HDHI Admission data.csv`. Group admissions by `MRD No.` and resolve ambiguous `D.O.A` dates with `month year`. [Kaggle release](https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data) · [Bollepalli et al., Diagnostics, 2022](https://doi.org/10.3390/diagnostics12020241) · [Source attribution and reuse terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **United States** · CDC / National Center for Health Statistics, NHANES 2013–2014. Join `demographic.csv` and `questionnaire.csv` by unique `SEQN`. [Kaggle release](https://www.kaggle.com/datasets/cdc/national-health-and-nutrition-examination-survey) · [Medical conditions codebook](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/MCQ_H.htm) · [Data use agreement](https://www.cdc.gov/nchs/policy/data-user-agreement.html)

| Variable | India | NHANES | Handling |
|---|---|---|---|
| Age | AGE | RIDAGEYR | Include ages 20 and up, cap at 80 before scaling |
| Recorded sex | GENDER | RIAGENDR | Map 1 to M and 2 to F in NHANES |
| Diabetes | DM | DIQ010 | Map yes/no to 1/0, exclude borderline responses |
| Hypertension | HTN | BPQ020 | Map yes/no to 1/0 |
| Outcome | CAD | MCQ160C | Chart history of CAD in India and self-reported prior CHD diagnosis in the US |

NHANES encodes yes as 1 and no as 2. Unknown, refused and missing responses are excluded for required fields. The interview weight WTINT2YR, stratum SDMVSTRA and sampling unit SDMVPSU support survey estimates. The classifier receives only the first four variables in the table.
