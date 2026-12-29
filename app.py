"""FairRehab - fairness-aware rehab referral assistant (Streamlit), Hebrew / English."""
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FairRehab", page_icon="🏥", layout="centered")

# ---------------------------------------------------------------- language
if "lang" not in st.session_state:
    st.session_state.lang = "he"

top_l, top_r = st.columns([4, 1])
with top_r:
    if st.button("English" if st.session_state.lang == "he" else "עברית", use_container_width=True):
        st.session_state.lang = "en" if st.session_state.lang == "he" else "he"
        st.rerun()
HE = st.session_state.lang == "he"

if HE:
    st.markdown(
        "<style>.stApp, .stMarkdown, .stAlert, label, .stCaption, h1, h2, h3, p, li "
        "{direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)

TXT = {
    "title": ("🏥 FairRehab: המלצה הוגנת להפניה לשיקום", "🏥 FairRehab: Rehab Referral Assistant"),
    "caption": ("כלי תמיכה בהחלטה: האם להפנות מטופל להמשך טיפול ושיקום לאחר שחרור מבית החולים. "
                "ההמלצה תומכת בשיקול הדעת של הצוות הרפואי ואינה מחליפה אותו.",
                "Decision support for referring patients to continued care or rehabilitation after hospital discharge. "
                "The recommendation supports, and never replaces, the clinical team's judgement."),
    "patient": ("פרטי המטופל", "Patient details"),
    "stay": ("האשפוז הנוכחי", "Current hospital stay"),
    "history": ("היסטוריה (בשנה האחרונה)", "History (past year)"),
    "diabetes": ("טיפול בסוכרת", "Diabetes treatment"),
    "submit": ("קבל המלצה", "Get recommendation"),
    "refer": ("### מומלץ להפנות להמשך טיפול / שיקום\nהסתברות משוערת: **{p:.0%}**",
              "### Recommend referral to continued care / rehab\nEstimated probability: **{p:.0%}**"),
    "home": ("### שחרור הביתה כנראה מתאים\nהסתברות משוערת לצורך בהמשך טיפול: **{p:.0%}**",
             "### Discharge home is likely appropriate\nEstimated probability of needing continued care: **{p:.0%}**"),
    "why": ("למה ההמלצה הזו?", "Why this recommendation?"),
    "why_cap": ("ערך חיובי דוחף להפניה, ערך שלילי דוחף לשחרור הביתה.",
                "Positive values push toward referral, negative values toward discharge home."),
    "contrib": ("השפעה", "contribution"),
    "fair": ("הוגנות ושקיפות", "Fairness and transparency"),
    "fair_md": ("- **המודל:** רגרסיה לוגיסטית שאומנה עם משקלות בפונקציית ההפסד, שנותנים משקל גבוה יותר "
                "לצירופים נדירים של גזע × תוצאה (שיטת In-processing).\n"
                "- **הגזע אינו קלט של המערכת.** הוא שימש רק לחישוב המשקלות באימון.\n"
                "- **מטרת ההוגנות:** Equal Opportunity, כלומר Recall דומה בכל הקבוצות, כי פספוס מטופל "
                "שזקוק לשיקום (FN) חמור יותר מהפניה מיותרת (FP).",
                "- **Model:** logistic regression trained with a re-weighted loss that gives more weight to rare "
                "race × outcome groups (in-processing mitigation).\n"
                "- **Race is not an input.** It was used only to compute training weights.\n"
                "- **Fairness goal:** Equal Opportunity, meaning similar recall across groups, because missing a patient "
                "who needs rehab (FN) is costlier than an unnecessary referral (FP)."),
    "metric": ("מדד", "metric"),
    "test": ("סט בדיקה", "test set"),
    "metrics": (["Accuracy", "Recall", "פער Equalized Odds (גזע)", "Recall הנמוך ביותר בין הגזעים",
                 "Recall הנמוך ביותר בין קבוצות הגיל"],
                ["Accuracy", "Recall", "Equalized Odds diff (race)", "Lowest recall across races",
                 "Lowest recall across age groups"]),
    "limit": ("מגבלה ידועה: ה־Recall אצל מטופלים מתחת לגיל 50 נשאר נמוך, ולכן יש לבחון מטופלים צעירים בזהירות. "
              "התוויות באימון משקפות החלטות הפניה מהעבר, שייתכן שהיו מוטות בעצמן.",
              "Known limitation: recall for patients under 50 remains low. Clinicians should review young patients "
              "with care. Training labels reflect past referral decisions, which may themselves be biased."),
    "missing": ("הקובץ referral_model.joblib לא נמצא. יש לשים אותו ליד app.py או בתיקייה models.",
                "referral_model.joblib not found. Put it next to app.py or in models/."),
}


def t(key):
    return TXT[key][0 if HE else 1]


# field labels (also used for the explanation chart)
LABELS = {
    "age": ("קבוצת גיל", "Age group"),
    "gender": ("מגדר", "Gender"),
    "admission_type_id": ("סוג האשפוז", "Admission type"),
    "admission_source_id": ("מקור האשפוז", "Admission source"),
    "time_in_hospital": ("ימי אשפוז", "Days in hospital"),
    "number_diagnoses": ("מספר אבחנות", "Number of diagnoses"),
    "num_lab_procedures": ("בדיקות מעבדה", "Lab tests"),
    "num_procedures": ("פרוצדורות", "Procedures"),
    "num_medications": ("תרופות", "Medications"),
    "number_inpatient": ("אשפוזים קודמים", "Inpatient visits"),
    "number_emergency": ("ביקורי מיון", "Emergency visits"),
    "number_outpatient": ("ביקורי מרפאה", "Outpatient visits"),
    "A1Cresult": ("תוצאת HbA1c", "HbA1c result"),
    "max_glu_serum": ("גלוקוז מרבי בדם", "Max glucose serum"),
    "insulin": ("אינסולין", "Insulin"),
    "diabetesMed": ("נרשמה תרופה לסוכרת", "Diabetes medication prescribed"),
    "change": ("שינוי בתרופות", "Medication changed"),
}


def lab(key):
    return LABELS[key][0 if HE else 1]


OPTIONS = {
    "gender": {"Female": ("נקבה", "Female"), "Male": ("זכר", "Male")},
    "admission_type_id": {"1": ("דחוף (מיון)", "Emergency"), "2": ("בהול", "Urgent"), "3": ("מתוכנן", "Elective"),
                          "5": ("לא זמין", "Not available"), "6": ("ריק", "NULL"), "7": ("מרכז טראומה", "Trauma center"),
                          "8": ("לא ממופה", "Not mapped")},
    "admission_source_id": {"7": ("חדר מיון", "Emergency room"), "1": ("הפניית רופא", "Physician referral"),
                            "2": ("הפניית מרפאה", "Clinic referral"), "4": ("העברה מבית חולים", "Transfer from a hospital"),
                            "6": ("העברה ממוסד בריאות אחר", "Transfer from another health facility"),
                            "5": ("העברה ממוסד סיעודי", "Transfer from a nursing facility (SNF)"),
                            "17": ("ריק", "NULL")},
    "A1Cresult": {"None": ("לא נבדק", "None"), "Norm": ("תקין", "Norm"), ">7": (">7", ">7"), ">8": (">8", ">8")},
    "max_glu_serum": {"None": ("לא נבדק", "None"), "Norm": ("תקין", "Norm"), ">200": (">200", ">200"),
                      ">300": (">300", ">300")},
    "insulin": {"No": ("לא", "No"), "Steady": ("קבוע", "Steady"), "Up": ("הועלה", "Up"), "Down": ("הופחת", "Down")},
    "diabetesMed": {"Yes": ("כן", "Yes"), "No": ("לא", "No")},
    "change": {"No": ("לא", "No"), "Ch": ("כן", "Yes")},
}


def pick(col, key, index=0):
    opts = OPTIONS[key]
    return col.selectbox(lab(key), list(opts), index=index, format_func=lambda v: opts[v][0 if HE else 1])


@st.cache_resource
def load_bundle():
    for path in ("referral_model.joblib", os.path.join("models", "referral_model.joblib")):
        if os.path.exists(path):
            return joblib.load(path)
    return None


bundle = load_bundle()
if bundle is None:
    st.error(t("missing"))
    st.stop()
model, num, cat = bundle["model"], bundle["num"], bundle["cat"]
pre, clf = model.named_steps["pre"], model.named_steps["clf"]

AGES = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]

with top_l:
    st.title(t("title"))
st.caption(t("caption"))

with st.form("patient"):
    st.subheader(t("patient"))
    c1, c2 = st.columns(2)
    age = c1.selectbox(lab("age"), AGES, index=7, format_func=lambda a: a[1:-1].replace("-", "–"))
    gender = pick(c2, "gender")
    adm_type = pick(c1, "admission_type_id")
    adm_src = pick(c2, "admission_source_id")

    st.subheader(t("stay"))
    c1, c2 = st.columns(2)
    time_in_hospital = c1.slider(lab("time_in_hospital"), 1, 14, 4)
    number_diagnoses = c2.slider(lab("number_diagnoses"), 1, 16, 7)
    num_lab_procedures = c1.slider(lab("num_lab_procedures"), 1, 130, 43)
    num_procedures = c2.slider(lab("num_procedures"), 0, 6, 1)
    num_medications = c1.slider(lab("num_medications"), 1, 80, 16)

    st.subheader(t("history"))
    c1, c2, c3 = st.columns(3)
    number_inpatient = c1.number_input(lab("number_inpatient"), 0, 25, 0)
    number_emergency = c2.number_input(lab("number_emergency"), 0, 80, 0)
    number_outpatient = c3.number_input(lab("number_outpatient"), 0, 45, 0)

    st.subheader(t("diabetes"))
    c1, c2 = st.columns(2)
    a1c = pick(c1, "A1Cresult")
    glu = pick(c2, "max_glu_serum")
    insulin = pick(c1, "insulin")
    diabetes_med = pick(c2, "diabetesMed")
    change = pick(c1, "change")
    submitted = st.form_submit_button(t("submit"), type="primary")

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
        st.success(t("refer").format(p=p))
    else:
        st.info(t("home").format(p=p))
    st.progress(float(p))

    # Explanation: each feature's contribution to the log-odds (coefficient x transformed value)
    x = pre.transform(row)[0]
    contrib = clf.coef_[0] * x
    owner = []
    for n in pre.get_feature_names_out():
        kind, rest = n.split("__", 1)
        owner.append(rest if kind == "num" else next(c for c in cat if rest.startswith(c + "_")))
    per_feature = pd.Series(contrib, index=owner).groupby(level=0).sum()
    top = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index).head(6)
    top.index = [lab(k) if k in LABELS else k for k in top.index]
    st.subheader(t("why"))
    st.caption(t("why_cap"))
    st.bar_chart(top.rename(t("contrib")).to_frame(), horizontal=True)

with st.expander(t("fair")):
    m = bundle.get("metrics", {})
    st.markdown(t("fair_md"))
    if m is not None and len(m):
        st.dataframe(pd.DataFrame({
            t("metric"): t("metrics"),
            t("test"): [m["accuracy"], m["recall"], m["EO_diff_race"], m["min_recall_race"], m["min_recall_age_group"]],
        }), hide_index=True)
    st.warning(t("limit"))
