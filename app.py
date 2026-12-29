"""Rehab Referral Assistant - fairness-aware decision support (Streamlit)."""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rehab Referral Assistant", page_icon="🏥", layout="centered")


@st.cache_resource
def load_bundle():
    import os
    for path in ("referral_model.joblib", os.path.join("models", "referral_model.joblib")):
        if os.path.exists(path):
            return joblib.load(path)
    st.error("referral_model.joblib not found. Put it next to app.py or in models/.")
    st.stop()


bundle = load_bundle()
model, num, cat = bundle["model"], bundle["num"], bundle["cat"]
pre, clf = model.named_steps["pre"], model.named_steps["clf"]

ADMISSION_TYPE = {"1": "Emergency", "2": "Urgent", "3": "Elective", "5": "Not available", "6": "NULL", "7": "Trauma center", "8": "Not mapped"}
ADMISSION_SOURCE = {"7": "Emergency room", "1": "Physician referral", "2": "Clinic referral", "4": "Transfer from a hospital",
                    "6": "Transfer from another health facility", "5": "Transfer from a nursing facility (SNF)", "17": "NULL"}
AGES = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]

st.title("🏥 Rehab Referral Assistant")
st.caption("Decision support for referring patients to continued care or rehabilitation after hospital discharge. "
           "The recommendation supports, and never replaces, the clinical team's judgement.")

with st.form("patient"):
    st.subheader("Patient details")
    c1, c2 = st.columns(2)
    age = c1.selectbox("Age group", AGES, index=7)
    gender = c2.selectbox("Gender", ["Female", "Male"])
    adm_type = c1.selectbox("Admission type", list(ADMISSION_TYPE), format_func=ADMISSION_TYPE.get)
    adm_src = c2.selectbox("Admission source", list(ADMISSION_SOURCE), format_func=ADMISSION_SOURCE.get)

    st.subheader("Current hospital stay")
    c1, c2 = st.columns(2)
    time_in_hospital = c1.slider("Days in hospital", 1, 14, 4)
    number_diagnoses = c2.slider("Number of diagnoses", 1, 16, 7)
    num_lab_procedures = c1.slider("Lab tests", 1, 130, 43)
    num_procedures = c2.slider("Procedures", 0, 6, 1)
    num_medications = c1.slider("Medications", 1, 80, 16)

    st.subheader("History (past year)")
    c1, c2, c3 = st.columns(3)
    number_inpatient = c1.number_input("Inpatient visits", 0, 25, 0)
    number_emergency = c2.number_input("Emergency visits", 0, 80, 0)
    number_outpatient = c3.number_input("Outpatient visits", 0, 45, 0)

    st.subheader("Diabetes treatment")
    c1, c2 = st.columns(2)
    a1c = c1.selectbox("HbA1c result", ["None", "Norm", ">7", ">8"])
    glu = c2.selectbox("Max glucose serum", ["None", "Norm", ">200", ">300"])
    insulin = c1.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
    diabetes_med = c2.selectbox("Diabetes medication prescribed", ["Yes", "No"])
    change = c1.selectbox("Medication changed", ["No", "Ch"], format_func=lambda v: "Yes" if v == "Ch" else "No")
    submitted = st.form_submit_button("Get recommendation", type="primary")

if submitted:
    row = pd.DataFrame([{
        "time_in_hospital": time_in_hospital, "num_lab_procedures": num_lab_procedures,
        "num_procedures": num_procedures, "num_medications": num_medications,
        "number_outpatient": number_outpatient, "number_emergency": number_emergency,
        "number_inpatient": number_inpatient, "number_diagnoses": number_diagnoses,
        "gender": gender, "age": age, "admission_type_id": adm_type, "admission_source_id": adm_src,
        "A1Cresult": a1c, "max_glu_serum": glu, "insulin": insulin, "change": change, "diabetesMed": diabetes_med,
    }])[num + cat]

    p = model.predict_proba(row)[0, 1]
    st.divider()
    if p >= 0.5:
        st.success(f"### Recommend referral to continued care / rehab\nEstimated probability: **{p:.0%}**")
    else:
        st.info(f"### Discharge home is likely appropriate\nEstimated probability of needing continued care: **{p:.0%}**")
    st.progress(float(p))

    # Explanation: each feature's contribution to the log-odds (coefficient x transformed value)
    x = pre.transform(row)[0]
    contrib = clf.coef_[0] * x
    names = pre.get_feature_names_out()
    owner = []
    for n in names:
        kind, rest = n.split("__", 1)
        owner.append(rest if kind == "num" else next(c for c in cat if rest.startswith(c + "_")))
    per_feature = pd.Series(contrib, index=owner).groupby(level=0).sum()
    top = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index).head(6)
    st.subheader("Why this recommendation?")
    st.caption("Positive values push toward referral, negative values toward discharge home.")
    st.bar_chart(top.rename("contribution").to_frame(), horizontal=True)

with st.expander("Fairness and transparency"):
    m = bundle.get("metrics", {})
    st.markdown(
        "- **Model:** logistic regression trained with a re-weighted loss that gives more weight to rare "
        "race × outcome groups (in-processing mitigation).\n"
        "- **Race is not an input.** It was used only to compute training weights.\n"
        "- **Fairness goal:** Equal Opportunity, meaning similar recall across groups, because missing a patient "
        "who needs rehab (FN) is costlier than an unnecessary referral (FP).")
    if m:
        st.dataframe(pd.DataFrame({
            "metric": ["Accuracy", "Recall", "Equalized Odds diff (race)", "Lowest recall across races",
                       "Lowest recall across age groups"],
            "test set": [m["accuracy"], m["recall"], m["EO_diff_race"], m["min_recall_race"], m["min_recall_age_group"]],
        }), hide_index=True)
    st.warning("Known limitation: recall for patients under 50 remains low. Clinicians should review young patients "
               "with care. Training labels reflect past referral decisions, which may themselves be biased.")
