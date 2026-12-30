# FairRehab: Fairness-Aware Rehab Referral

> פרויקט סיום בקורס אתיקה יישומית בפיתוח מערכות AI: הוגנות אלגוריתמית, זיהוי הטיות וטיפול בנתונים לא מאוזנים.

FairRehab is a decision-support system that recommends, at hospital discharge, whether a diabetic patient should be **referred to continued care / rehabilitation** or **discharged home**. The focus is not only accuracy but **fairness across race and age groups**.

**Live app:** https://rehab-referral-fairness.streamlit.app

## Results at a glance

| Model | Accuracy | Recall | F1 | Equalized Odds diff (race) | Lowest recall across races |
|---|---|---|---|---|---|
| Baseline (Logistic Regression) | 0.751 | 0.481 | 0.556 | 0.202 | 0.303 |
| **Chosen: re-weighted loss, no race feature (2b)** | 0.704 | **0.772** | 0.628 | **0.131** | **0.686** |

The baseline missed 70% of Asian and Hispanic patients who needed rehab, and it *amplified* the gap found in historical decisions (1.6x to 3x). The chosen model closes most of the race gap without using race at prediction time.

## Dataset

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296) (UCI), 101,766 admissions.

- **Target `referred`:** 1 = discharge codes 3 (SNF), 6 (home health), 22 (rehab facility); 0 = code 1 (home). Other codes (death, hospice, transfers, unknown) are excluded, and 3 rows with gender `Unknown/Invalid` are removed. 89,080 admissions remain, 32.4% referred. Each row is one hospital admission; the same person can appear more than once (about 71,500 distinct patients).
- **Protected attributes:** race, age group (<50, 50-70, 70+), gender.

## Method

1. **EDA:** class imbalance (32% positive), under-representation (Asian 0.7%, Hispanic 2%), referral gap by race within the same age group.
2. **Fairness definition:** a false negative (a patient who needs rehab sent home) is the costliest error, so the main metric is **Equal Opportunity** (equal recall), measured as Equalized Odds difference. Demographic Parity and Disparate Impact are reported as secondary metrics.
3. **Baseline:** Logistic Regression on raw data, 75/25 stratified split.
4. **Mitigation** (sensitive attribute: race):

| # | Stage | Method |
|---|---|---|
| 1 | Pre-processing | SMOTE |
| 2 | In-processing | Re-weighted loss (weight per race x label cell) |
| 3 | In-processing | Exponentiated Gradient, TPR parity (Fairlearn) |
| 4 | Post-processing | Group-specific thresholds (Fairlearn ThresholdOptimizer) |
| 2b | In-processing | Method 2 without race as an input feature (**chosen**) |

Full comparison: [`results/comparison.csv`](results/comparison.csv).

## Repository structure

```
app.py                            Streamlit app (prediction + explanation + fairness panel)
referral_model.joblib             Chosen model 2b (scikit-learn Pipeline + its fairness metrics)
requirements.txt                  App dependencies (scikit-learn pinned to 1.6.1)
.streamlit/config.toml            App theme (light mode, colours)
notebooks/fairness_project.ipynb  Full analysis, one section per project stage:
                                    0 setup | A data + EDA | B fairness metrics + baseline
                                    C five mitigation methods + comparison | D save the model
results/                          Charts and comparison table used in the report and slides
```

## How to run

**Analysis notebook (Google Colab):** open `notebooks/fairness_project.ipynb` in Colab and choose *Runtime > Run all*. It mounts Google Drive and saves data, results and the model under `MyDrive/fairness-project/`.

**App (locally):**
```bash
pip install -r requirements.txt
streamlit run app.py
```
The model file `referral_model.joblib` is already in the repository, next to `app.py`. To use a model you retrained in Colab, copy it from `MyDrive/fairness-project/models/` to the same place. The model was trained with scikit-learn 1.6.1, pinned in `requirements.txt`.

**App (online):** already deployed at https://rehab-referral-fairness.streamlit.app . To deploy your own copy, use [Streamlit Community Cloud](https://share.streamlit.io) with `app.py` as the entry point and Python 3.12.

## Limitations

- Labels reflect past clinicians' decisions, not true need, so historical bias may remain in the "ground truth".
- Recall for patients under 50 remains low (0.24); balancing was done by race only.
- Small groups (149 Asian patients in the test set) make their metrics less stable.
- Data is from US hospitals, 1999-2008, diabetic patients only.

The system supports clinical decisions and does not replace the clinical team.
