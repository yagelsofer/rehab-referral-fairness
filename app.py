"""FairRehab - fairness-aware rehab referral assistant (Streamlit). Hebrew / English."""
import html
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FairRehab", page_icon="🏥", layout="centered", initial_sidebar_state="collapsed")

# Palette (same as the presentation)
INK, PAPER, PAPER2, ACCENT, ACCENT_SOFT, WARM, BODY, LINE = (
    "#14213D", "#F7F5F0", "#ECE8DF", "#0F766E", "#D7EFEA", "#C2410C", "#4A5568", "#DDD8CC")

# ------------------------------------------------------------------ language
lang = st.session_state.get("lang") or "he"
HE = lang == "he"
DIR, ALIGN, OPP = ("rtl", "right", "left") if HE else ("ltr", "left", "right")


def L(he, en):
    """Return the Hebrew or English text, according to the selected language."""
    return he if HE else en


# ------------------------------------------------------------------ styling
st.html(f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700;800&family=Rubik:wght@600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stApp, button, input, textarea, select, label, p, li, div {{
  font-family: 'Heebo', system-ui, sans-serif;
}}
.stApp {{ background: {PAPER}; }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{
  display: none !important;
}}
header[data-testid="stHeader"] {{ display: none !important; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 860px; }}

/* force a light look even when the OS / browser is in dark mode */
.stApp, [data-testid="stMain"] {{ background:{PAPER} !important; color:{INK}; color-scheme: light; }}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="input"] > div, [data-testid="stNumberInput"] input,
[data-baseweb="base-input"] {{ background:#FFFFFF !important; color:{INK} !important; border-color:{LINE} !important; }}
[data-baseweb="select"] div, [data-baseweb="select"] span, [data-baseweb="select"] input {{ color:{INK} !important; }}
[data-testid="stNumberInputContainer"] {{ border:1px solid {LINE} !important; border-radius:8px; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:{LINE} !important; }}
[data-baseweb="select"] svg, [data-testid="stNumberInput"] button svg {{ fill:#94A3B8 !important; color:#94A3B8 !important; }}
[data-testid="stNumberInput"] button {{ background:#FFFFFF !important; color:{BODY} !important; border-color:{LINE} !important; }}
[data-testid="stNumberInput"] button:hover {{ background:{ACCENT_SOFT} !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {{ background:#FFFFFF !important; color:{INK} !important; }}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{ background:{ACCENT_SOFT} !important; }}
[data-testid="stSlider"] [role="slider"] {{ background:{ACCENT} !important; box-shadow:none !important; }}
[data-testid="stSliderThumbValue"] {{ color:{ACCENT} !important; font-weight:700; }}
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{ color:#94A3B8 !important; }}
.stButton > button {{ background:#FFFFFF !important; color:{INK} !important; }}
.stButton > button p {{ color:inherit !important; }}
.stTabs [data-baseweb="tab"] p {{ color:{BODY}; }}
.stTabs [aria-selected="true"] p {{ color:{ACCENT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT} !important; }}

/* direction */
[data-testid="stSelectbox"], .stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] {{ direction: {DIR}; }}
.stTabs > div:first-child {{ direction: {DIR}; }}
[data-testid="stWidgetLabel"] {{ width:100%; }}
.stTabs [data-baseweb="tab-panel"], [data-testid="stHorizontalBlock"] {{ direction: ltr; }}
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] {{
  direction: {DIR}; text-align: {ALIGN};
}}
[data-testid="stSlider"], [data-testid="stSlider"] div {{ direction: ltr !important; }}
[data-testid="stSlider"] label, [data-testid="stSlider"] [data-testid="stWidgetLabel"] {{ width:100%; direction:{DIR} !important; text-align:{ALIGN}; }}
[data-testid="stSlider"] [data-testid="stWidgetLabel"] * {{ direction:{DIR} !important; text-align:{ALIGN}; }}
[data-testid="stNumberInput"] input {{ direction: ltr; }}
[data-testid="stNumberInput"] input {{ text-align: center; }}

/* headings and text */
h1, h2, h3, h4 {{ color: {INK}; font-family: 'Rubik', 'Heebo', sans-serif; letter-spacing: 0; }}
p, li, label {{ color: {BODY}; }}
[data-testid="stWidgetLabel"] p {{ font-weight: 500; color: {INK}; font-size: 0.92rem; }}

/* bordered containers = cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  background: #FFFFFF; border: 1px solid {LINE} !important; border-radius: 16px;
  box-shadow: 0 1px 2px rgba(20,33,61,.04);
}}
.sec {{ display:flex; align-items:center; gap:10px; margin: 2px 0 6px; }}
.sec .ic {{ width:34px; height:34px; border-radius:10px; background:{ACCENT_SOFT}; display:flex;
  align-items:center; justify-content:center; font-size:18px; }}
.sec .tt {{ font-family:'Rubik','Heebo',sans-serif; font-weight:700; color:{INK}; font-size:1.05rem; }}

/* hero */
.hero {{ background: {INK}; border-radius: 20px; padding: 30px 34px 26px; color: {PAPER}; direction:{DIR};
  text-align:{ALIGN}; position: relative; overflow: hidden; margin-bottom: 8px; }}
.hero:after {{ content:""; position:absolute; {OPP}:-60px; top:-60px; width:220px; height:220px; border-radius:50%;
  background: radial-gradient(circle, rgba(15,118,110,.55), rgba(15,118,110,0) 70%); }}
.hero .eyebrow {{ color:#5EEAD4; font-weight:700; font-size:.8rem; letter-spacing:.04em; margin-bottom:6px; }}
.hero h1 {{ color:#FFFFFF; font-size:2.5rem; margin:0 0 4px; padding:0; line-height:1.1; }}
.hero .sub {{ color:#CBD5E1; font-size:1.08rem; margin:0 0 16px; }}
.chips {{ display:flex; flex-wrap:wrap; gap:8px; }}
.chip {{ background: rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.16); color:#E2E8F0;
  border-radius:999px; padding:4px 12px; font-size:.82rem; }}

/* buttons */
.stButton > button, .stFormSubmitButton > button {{ border-radius: 12px; font-weight: 600; border:1px solid {LINE}; }}
.stFormSubmitButton > button {{ background:{ACCENT}; color:#fff; border:none; padding:.7rem 1rem; font-size:1.05rem;
  width:100%; box-shadow: 0 4px 14px rgba(15,118,110,.25); }}
.stFormSubmitButton > button:hover {{ background:#0B5F58; color:#fff; }}
.stFormSubmitButton {{ width:100%; margin-top:6px; }}
.stFormSubmitButton > button p, .stFormSubmitButton > button div {{ color:#fff !important; font-weight:700; font-size:1.05rem; }}
.result {{ margin-bottom: 14px; }}
.stButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
[data-testid="stForm"] {{ border:none; padding:0; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; padding: 10px 14px; }}
.stTabs [aria-selected="true"] {{ color:{ACCENT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT}; }}

/* result */
.result {{ border-radius:18px; padding:24px 26px; direction:{DIR}; text-align:{ALIGN}; margin-top:6px; }}
.result.refer {{ background:{ACCENT}; color:#fff; }}
.result.home {{ background:#FFFFFF; border:1px solid {LINE}; color:{INK}; }}
.result .lbl {{ font-size:.85rem; font-weight:700; letter-spacing:.03em; opacity:.85; }}
.result .head {{ font-family:'Rubik','Heebo',sans-serif; font-size:1.7rem; font-weight:800; margin:4px 0 14px; line-height:1.2; }}
.result .row {{ display:flex; align-items:flex-end; gap:18px; }}
.result .pct {{ font-family:'Rubik',sans-serif; font-size:3.2rem; font-weight:800; line-height:1; }}
.result .pct-l {{ font-size:.9rem; opacity:.85; padding-bottom:6px; }}
.gauge {{ position:relative; height:12px; border-radius:999px; margin:18px 0 6px; direction:ltr; }}
.refer .gauge {{ background:rgba(255,255,255,.25); }}
.home .gauge {{ background:{PAPER2}; }}
.gauge .fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; }}
.refer .gauge .fill {{ background:#fff; }}
.home .gauge .fill {{ background:{INK}; }}
.gauge .thr {{ position:absolute; left:50%; top:-5px; bottom:-5px; width:2px; background:{WARM}; }}
.gauge-l {{ display:flex; justify-content:space-between; font-size:.78rem; opacity:.8; direction:ltr; }}
.note {{ font-size:.85rem; margin-top:12px; opacity:.9; }}

/* explanation bars */
.why {{ direction:{DIR}; text-align:{ALIGN}; }}
.why .r {{ display:grid; grid-template-columns: 190px 1fr 58px; align-items:center; gap:12px; padding:7px 0;
  border-bottom:1px dashed {LINE}; }}
.why .r:last-child {{ border-bottom:none; }}
.why .n {{ color:{INK}; font-weight:500; font-size:.92rem; line-height:1.25; }}
.why .n small {{ display:block; color:{BODY}; font-weight:400; font-size:.8rem; }}
.why .t {{ height:14px; background:{PAPER2}; border-radius:999px; overflow:hidden; display:flex;
  justify-content:flex-start; }}
.why .b {{ height:100%; border-radius:999px; }}
.why .v {{ font-family:'Rubik',sans-serif; font-weight:700; font-size:.9rem; direction:ltr; text-align:{OPP}; }}
.legend {{ display:flex; gap:18px; font-size:.82rem; color:{BODY}; margin:4px 0 10px; direction:{DIR}; }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-inline-end:6px; vertical-align:-1px; }}

/* metric tiles */
.tiles {{ display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; direction:{DIR}; }}
.tile {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:14px 16px; text-align:{ALIGN}; }}
.tile .k {{ font-size:.8rem; color:{BODY}; font-weight:500; min-height:2.2em; }}
.tile .val {{ font-family:'Rubik',sans-serif; font-size:1.8rem; font-weight:800; color:{INK}; line-height:1.1; direction:ltr;
  text-align:{ALIGN}; }}
.tile .d {{ font-size:.8rem; font-weight:600; color:{ACCENT}; direction:{DIR}; }}
.tile .d.bad {{ color:{WARM}; }}

/* recall by race chart */
.rr {{ direction:{DIR}; }}
.rr .r {{ display:grid; grid-template-columns: 110px 1fr; gap:12px; align-items:center; margin:10px 0; }}
.rr .n {{ font-weight:600; color:{INK}; font-size:.92rem; }}
.rr .bars {{ display:flex; flex-direction:column; gap:4px; }}
.rr .bar {{ height:16px; border-radius:6px; position:relative; }}
.rr .bar span {{ position:absolute; top:-1px; font-size:.75rem; font-weight:700; font-family:'Rubik',sans-serif; }}
.callout {{ background:#FFF7ED; border:1px solid #FED7AA; border-radius:14px; padding:14px 16px; color:#7C2D12;
  direction:{DIR}; text-align:{ALIGN}; font-size:.92rem; }}
.callout b {{ color:#7C2D12; }}
.info {{ background:{ACCENT_SOFT}; border-radius:14px; padding:14px 16px; color:#134E4A; direction:{DIR};
  text-align:{ALIGN}; font-size:.92rem; }}
table.cmp {{ width:100%; border-collapse:collapse; font-size:.86rem; direction:{DIR}; background:#fff;
  border-radius:12px; overflow:hidden; }}
table.cmp th {{ background:{INK}; color:#fff; font-weight:600; padding:9px 8px; text-align:{ALIGN}; }}
table.cmp td {{ padding:8px; border-bottom:1px solid {LINE}; color:{INK}; text-align:{ALIGN}; }}
table.cmp td.num, table.cmp th.num {{ text-align:center; direction:ltr; }}
table.cmp tr.win td {{ background:{ACCENT_SOFT}; font-weight:700; }}
.foot {{ text-align:center; color:#8A8577; font-size:.8rem; margin-top:28px; direction:{DIR}; }}
@media (max-width: 640px) {{
  .tiles {{ grid-template-columns: 1fr 1fr; }}
  .why .r {{ grid-template-columns: 120px 1fr 50px; }}
  .hero h1 {{ font-size:2rem; }}
}}
</style>
""")


# ------------------------------------------------------------------ model
@st.cache_resource
def load_bundle():
    """Load the chosen model (2b) once and cache it. Looks next to app.py and in models/."""
    for path in ("referral_model.joblib", os.path.join("models", "referral_model.joblib")):
        if os.path.exists(path):
            return joblib.load(path)
    return None


bundle = load_bundle()
if bundle is None:
    st.error(L("הקובץ referral_model.joblib לא נמצא. יש לשים אותו ליד app.py או בתיקייה models.",
               "referral_model.joblib not found. Put it next to app.py or in models/."))
    st.stop()
model, num, cat = bundle["model"], bundle["num"], bundle["cat"]
pre, clf = model.named_steps["pre"], model.named_steps["clf"]
raw_metrics = bundle.get("metrics")
M = dict(raw_metrics) if raw_metrics is not None else {}

# ------------------------------------------------------------------ labels
LABELS = {
    "age": ("גיל", "Age"),
    "gender": ("מגדר", "Gender"),
    "admission_type_id": ("סוג האשפוז", "Admission type"),
    "admission_source_id": ("הגיע מ־", "Admitted from"),
    "time_in_hospital": ("ימי אשפוז", "Days in hospital"),
    "number_diagnoses": ("מספר אבחנות", "Diagnoses"),
    "num_lab_procedures": ("בדיקות מעבדה", "Lab tests"),
    "num_procedures": ("פרוצדורות", "Procedures"),
    "num_medications": ("תרופות במהלך האשפוז", "Medications during stay"),
    "number_inpatient": ("אשפוזים", "Inpatient stays"),
    "number_emergency": ("ביקורי מיון", "ER visits"),
    "number_outpatient": ("ביקורי מרפאה", "Clinic visits"),
    "A1Cresult": ("HbA1c", "HbA1c"),
    "max_glu_serum": ("גלוקוז מרבי בדם", "Max blood glucose"),
    "insulin": ("אינסולין", "Insulin"),
    "diabetesMed": ("תרופה לסוכרת", "Diabetes medication"),
    "change": ("שינוי בתרופות", "Medication changed"),
}
OPTIONS = {
    "gender": {"Female": ("אישה", "Female"), "Male": ("גבר", "Male")},
    "admission_type_id": {"1": ("דחוף", "Emergency"), "2": ("בהול", "Urgent"), "3": ("מתוכנן (אלקטיבי)", "Elective"),
                          "7": ("מרכז טראומה", "Trauma center"), "5": ("לא ידוע", "Not available")},
    "admission_source_id": {"7": ("חדר מיון", "Emergency room"), "1": ("הפניית רופא", "Physician referral"),
                            "2": ("הפניית מרפאה", "Clinic referral"),
                            "4": ("העברה מבית חולים אחר", "Transfer from another hospital"),
                            "6": ("העברה ממוסד רפואי אחר", "Transfer from another health facility"),
                            "5": ("העברה ממוסד סיעודי", "Transfer from a nursing facility")},
    "A1Cresult": {"None": ("לא נבדק", "Not measured"), "Norm": ("תקין", "Normal"), ">7": ("מעל 7", "Above 7"),
                  ">8": ("מעל 8", "Above 8")},
    "max_glu_serum": {"None": ("לא נבדק", "Not measured"), "Norm": ("תקין", "Normal"), ">200": ("מעל 200", "Above 200"),
                      ">300": ("מעל 300", "Above 300")},
    "insulin": {"No": ("לא מקבל", "None"), "Steady": ("מינון קבוע", "Steady dose"), "Up": ("מינון הועלה", "Dose increased"),
                "Down": ("מינון הופחת", "Dose decreased")},
    "diabetesMed": {"Yes": ("כן", "Yes"), "No": ("לא", "No")},
    "change": {"No": ("לא", "No"), "Ch": ("כן", "Yes")},
}
AGES = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]


def lab(key):
    """Field label in the current language."""
    return LABELS[key][0 if HE else 1]


def age_txt(a):
    """Turn an age range from the dataset, e.g. '[70-80)', into '70–80' for display."""
    lo, hi = a[1:-1].split("-")
    return f"{lo}–{hi}"


def opt_txt(key, v):
    """Display text for option v of a select field, in the current language."""
    return OPTIONS[key][v][0 if HE else 1]


# ------------------------------------------------------------------ presets (demo patients)
DEFAULTS = dict(age="[70-80)", gender="Female", admission_type_id="1", admission_source_id="7", time_in_hospital=4,
                number_diagnoses=7, num_lab_procedures=43, num_procedures=1, num_medications=16, number_inpatient=0,
                number_emergency=0, number_outpatient=0, A1Cresult="None", max_glu_serum="None", insulin="No",
                diabetesMed="Yes", change="No")
PRESETS = {
    "old": dict(DEFAULTS, age="[80-90)", time_in_hospital=7, number_diagnoses=9, num_lab_procedures=55, num_medications=20,
                number_inpatient=1, insulin="Steady"),
    "young": dict(DEFAULTS, age="[40-50)", gender="Male", time_in_hospital=7, number_diagnoses=9, num_lab_procedures=55,
                  num_medications=20, number_inpatient=1, insulin="Steady"),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset(name):
    """Fill the form with one of the demo patients and clear the previous result."""
    for k, v in PRESETS[name].items():
        st.session_state[k] = v
    st.session_state.pop("result", None)


def reset_form():
    """Reset the form to the default values and clear the previous result."""
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.pop("result", None)


# ------------------------------------------------------------------ header
def cols(spec):
    """st.columns, ordered right-to-left in Hebrew (the page itself stays LTR so sliders work)."""
    if not HE:
        return st.columns(spec)
    return st.columns(spec[::-1] if isinstance(spec, list) else spec)[::-1]


def toggle_lang():
    """Switch between Hebrew and English (called by the language button)."""
    st.session_state["lang"] = "en" if (st.session_state.get("lang") or "he") == "he" else "he"


c_sp, c_lang = cols([4, 1])
with c_lang:
    st.button("🌐 English" if HE else "🌐 עברית", on_click=toggle_lang, use_container_width=True, key="lang_btn")

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">{L("מערכת תמיכה בהחלטה · אתיקה יישומית ב־AI", "Decision support · Applied AI ethics")}</div>
  <h1>FairRehab</h1>
  <p class="sub">{L("המלצה הוגנת על הפניה לשיקום לאחר שחרור מבית החולים",
                   "Fair recommendations for rehab referral after hospital discharge")}</p>
  <div class="chips">
    <span class="chip">{L("🛡️ ללא שדה גזע", "🛡️ No race input")}</span>
    <span class="chip">{L("⚖️ מכוון ל־Equal Opportunity", "⚖️ Tuned for Equal Opportunity")}</span>
    <span class="chip">{L("🔍 מסביר כל המלצה", "🔍 Explains every recommendation")}</span>
    <span class="chip">{L("🩺 הרופא מחליט", "🩺 The clinician decides")}</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_pred, tab_fair, tab_about = st.tabs([L("🩺  המלצה למטופל", "🩺  Patient recommendation"),
                                         L("⚖️  הוגנות המודל", "⚖️  Model fairness"),
                                         L("ℹ️  על המערכת", "ℹ️  About")])


def section(icon, title):
    """Section heading inside the form: an icon and a title."""
    st.markdown(f'<div class="sec"><div class="ic">{icon}</div><div class="tt">{title}</div></div>',
                unsafe_allow_html=True)


# ================================================================== TAB 1: prediction
with tab_pred:
    st.markdown(f'<p style="margin:6px 0 4px;">{L("מלאו את פרטי המטופל ביום השחרור, או טענו מטופל לדוגמה:", "Fill in the patient details at discharge, or load an example patient:")}</p>',
                unsafe_allow_html=True)
    b1, b2, b3 = cols(3)
    b1.button(L("👵 מטופלת בת 80+", "👵 Patient aged 80+"), on_click=apply_preset, args=("old",), use_container_width=True)
    b2.button(L("🧑 מטופל בן 40+ (אותם נתונים)", "🧑 Patient aged 40+ (same data)"), on_click=apply_preset,
              args=("young",), use_container_width=True)
    b3.button(L("↺ איפוס", "↺ Reset"), on_click=reset_form, use_container_width=True)

    with st.form("patient", border=False):
        with st.container(border=True):
            section("👤", L("פרטי המטופל", "Patient"))
            c1, c2 = cols(2)
            c1.selectbox(lab("age"), AGES, key="age", format_func=age_txt)
            c2.selectbox(lab("gender"), list(OPTIONS["gender"]), key="gender",
                         format_func=lambda v: opt_txt("gender", v))
            c1.selectbox(lab("admission_type_id"), list(OPTIONS["admission_type_id"]), key="admission_type_id",
                         format_func=lambda v: opt_txt("admission_type_id", v))
            c2.selectbox(lab("admission_source_id"), list(OPTIONS["admission_source_id"]), key="admission_source_id",
                         format_func=lambda v: opt_txt("admission_source_id", v))

        with st.container(border=True):
            section("🏥", L("האשפוז הנוכחי", "Current stay"))
            # number inputs, not sliders: Streamlit's slider draws its thumb mirrored in Hebrew-language browsers
            c1, c2, c3 = cols(3)
            c1.number_input(lab("time_in_hospital"), 1, 14, key="time_in_hospital")
            c2.number_input(lab("number_diagnoses"), 1, 16, key="number_diagnoses")
            c3.number_input(lab("num_procedures"), 0, 6, key="num_procedures")
            c1, c2, c3 = cols(3)
            c1.number_input(lab("num_lab_procedures"), 1, 130, key="num_lab_procedures")
            c2.number_input(lab("num_medications"), 1, 80, key="num_medications")

        with st.container(border=True):
            section("📅", L("שנה אחרונה לפני האשפוז", "Past year"))
            c1, c2, c3 = cols(3)
            c1.number_input(lab("number_inpatient"), 0, 25, key="number_inpatient")
            c2.number_input(lab("number_emergency"), 0, 80, key="number_emergency")
            c3.number_input(lab("number_outpatient"), 0, 45, key="number_outpatient")

        with st.container(border=True):
            section("💉", L("טיפול בסוכרת", "Diabetes care"))
            c1, c2 = cols(2)
            for i, key in enumerate(["A1Cresult", "max_glu_serum", "insulin", "diabetesMed"]):
                (c1 if i % 2 == 0 else c2).selectbox(lab(key), list(OPTIONS[key]), key=key,
                                                     format_func=lambda v, k=key: opt_txt(k, v))
            c1.selectbox(lab("change"), list(OPTIONS["change"]), key="change",
                         format_func=lambda v: opt_txt("change", v))

        submitted = st.form_submit_button(L("קבלו המלצה  ←", "Get recommendation  →"), type="primary", use_container_width=True)

    if submitted:
        st.session_state["result"] = True

    if st.session_state.get("result"):
        s = st.session_state
        # one-row table with the patient's data, in the column order the model was trained on (no race column)
        row = pd.DataFrame([{k: s[k] for k in DEFAULTS}])[num + cat]
        p = float(model.predict_proba(row)[0, 1])   # probability of referral
        refer = p >= 0.5                            # decision threshold 50%, as in the notebook
        cls = "refer" if refer else "home"
        head = L("מומלץ להפנות להמשך טיפול ושיקום", "Refer to continued care / rehab") if refer else \
            L("שחרור הביתה נראה מתאים", "Discharge home looks appropriate")
        note = L("ההמלצה היא כלי עזר. ההחלטה הסופית בידי הצוות הרפואי.",
                 "This is decision support. The final decision rests with the clinical team.")
        # known limitation: low recall under age 50, so a "home" result there gets a manual-review warning
        young_warn = ""
        if s["age"] in AGES[:5] and not refer:
            young_warn = (f'<div class="note">⚠️ {L("במטופלים מתחת לגיל 50 המודל מפספס יותר. מומלץ לבחון את המטופל ידנית.", "The model misses more patients under 50. A manual review is recommended.")}</div>')
        st.markdown(f"""
<div class="result {cls}">
  <div class="lbl">{L("ההמלצה", "RECOMMENDATION")}</div>
  <div class="head">{head}</div>
  <div class="row"><div class="pct">{p:.0%}</div>
    <div class="pct-l">{L("הסתברות משוערת לצורך בהמשך טיפול", "estimated probability of needing continued care")}</div></div>
  <div class="gauge"><div class="fill" style="width:{p * 100:.1f}%"></div><div class="thr"></div></div>
  <div class="gauge-l"><span>0%</span><span>{L("סף החלטה 50%", "threshold 50%")}</span><span>100%</span></div>
  <div class="note">{note}</div>{young_warn}
</div>""", unsafe_allow_html=True)

        # explanation ("why this recommendation"): for Logistic Regression, each feature's effect on the
        # score is coefficient x value. One-hot columns are summed back to their original field; top 6 shown.
        x = pre.transform(row)[0]
        contrib = clf.coef_[0] * x
        owner = []
        for n in pre.get_feature_names_out():
            kind, rest = n.split("__", 1)
            owner.append(rest if kind == "num" else next(c for c in cat if rest.startswith(c + "_")))
        per = pd.Series(contrib, index=owner).groupby(level=0).sum()
        top = per.reindex(per.abs().sort_values(ascending=False).index).head(6)
        mx = max(top.abs().max(), 1e-9)

        def value_txt(k):
            v = s[k]
            if k == "age":
                return age_txt(v)
            if k in OPTIONS:
                return opt_txt(k, v)
            return str(v)

        rows = ""
        for k, c in top.items():
            col = ACCENT if c > 0 else "#94A3B8"
            rows += (f'<div class="r"><div class="n">{html.escape(lab(k))}<small>{html.escape(value_txt(k))}</small></div>'
                     f'<div class="t"><div class="b" style="width:{abs(c) / mx * 100:.0f}%;background:{col}"></div></div>'
                     f'<div class="v" style="color:{col}">{c:+.2f}</div></div>')
        with st.container(border=True):
            section("🔍", L("למה ההמלצה הזו?", "Why this recommendation?"))
            st.markdown(f"""
<div class="legend"><span><i style="background:{ACCENT}"></i>{L("מגביר את הצורך בשיקום", "Pushes toward referral")}</span>
<span><i style="background:#94A3B8"></i>{L("מקטין את הצורך בשיקום", "Pushes toward home")}</span></div>
<div class="why">{rows}</div>
<p style="font-size:.8rem;margin-top:10px;">{L("ששת הגורמים שהשפיעו הכי הרבה על ההמלצה עבור המטופל הזה (תרומה לציון המודל).", "The six factors with the largest effect on this patient's score (contribution to the model's log-odds).")}</p>
""", unsafe_allow_html=True)

# ================================================================== TAB 2: fairness
RACES = [("Caucasian", "לבנים", "White"), ("AfricanAmerican", "שחורים", "Black"), ("Hispanic", "היספנים", "Hispanic"),
         ("Asian", "אסייתים", "Asian"), ("Other", "אחר", "Other")]
RECALL_BASE = {"Caucasian": .505, "AfricanAmerican": .380, "Hispanic": .341, "Asian": .303, "Other": .341}
RECALL_FAIR = {"Caucasian": .791, "AfricanAmerican": .686, "Hispanic": .693, "Asian": .727, "Other": .693}
COMPARE = [  # method, accuracy, recall, EO diff race, min recall race
    (L("0 · מודל בסיס", "0 · Baseline"), .751, .481, .202, .303),
    (L("1 · SMOTE (לפני האימון)", "1 · SMOTE (pre)"), .726, .723, .360, .394),
    (L("2 · משקלות (במהלך האימון)", "2 · Re-weighting (in)"), .720, .719, .121, .667),
    (L("3 · Exponentiated Gradient (במהלך)", "3 · Exponentiated Gradient (in)"), .752, .473, .125, .364),
    (L("4 · ספים לפי קבוצה (אחרי האימון)", "4 · Group thresholds (post)"), .713, .749, .170, .727),
    (L("2b · משקלות, בלי גזע (נבחר)", "2b · Re-weighting, no race (chosen)"), .704, .772, .131, .686),
]

with tab_fair:
    acc, rec = M.get("accuracy", .704), M.get("recall", .772)
    eo, mrr, mra = M.get("EO_diff_race", .131), M.get("min_recall_race", .686), M.get("min_recall_age_group", .244)
    st.markdown(f"""
<div class="tiles" style="margin-top:8px;">
 <div class="tile"><div class="k">{L("Recall כללי: מבין מי שצריך שיקום, כמה זוהו", "Recall: of those who needed rehab, how many were found")}</div>
   <div class="val">{rec:.2f}</div><div class="d">{L("לעומת 0.48 בבסיס", "vs 0.48 baseline")}</div></div>
 <div class="tile"><div class="k">{L("פער Equalized Odds בין הגזעים (0 = הוגן)", "Equalized Odds gap across races (0 = fair)")}</div>
   <div class="val">{eo:.3f}</div><div class="d">{L("לעומת 0.202 בבסיס", "vs 0.202 baseline")}</div></div>
 <div class="tile"><div class="k">{L("Recall בקבוצה החלשה ביותר (גזע)", "Recall of the worst-off race")}</div>
   <div class="val">{mrr:.2f}</div><div class="d">{L("לעומת 0.30 בבסיס", "vs 0.30 baseline")}</div></div>
 <div class="tile"><div class="k">Accuracy</div>
   <div class="val">{acc:.2f}</div><div class="d bad">{L("לעומת 0.75 בבסיס: המחיר", "vs 0.75 baseline: the trade-off")}</div></div>
 <div class="tile"><div class="k">{L("Recall מתחת לגיל 50", "Recall under age 50")}</div>
   <div class="val">{mra:.2f}</div><div class="d bad">{L("מגבלה ידועה", "Known limitation")}</div></div>
 <div class="tile"><div class="k">{L("שימוש בגזע בזמן החיזוי", "Race used at prediction")}</div>
   <div class="val">{L("לא", "No")}</div><div class="d">{L("רק לחישוב משקלות באימון", "Training weights only")}</div></div>
</div>""", unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        section("📊", L("Recall לפי גזע: מודל בסיס מול המודל ההוגן", "Recall by race: baseline vs fair model"))
        bars = ""
        for key, he, en in RACES:
            b, f = RECALL_BASE[key], RECALL_FAIR[key]
            bars += (f'<div class="r"><div class="n">{L(he, en)}</div><div class="bars">'
                     f'<div class="bar" style="width:{b * 100:.0f}%;background:#CBD5E1"><span style="{OPP}:-38px;color:{BODY}">{b:.2f}</span></div>'
                     f'<div class="bar" style="width:{f * 100:.0f}%;background:{ACCENT}"><span style="{OPP}:-38px;color:{ACCENT}">{f:.2f}</span></div>'
                     f'</div></div>')
        st.markdown(f"""
<div class="legend"><span><i style="background:#CBD5E1"></i>{L("מודל בסיס", "Baseline")}</span>
<span><i style="background:{ACCENT}"></i>{L("FairRehab (שיטה 2b)", "FairRehab (method 2b)")}</span></div>
<div class="rr" style="padding-{OPP}:44px;">{bars}</div>
<p style="font-size:.8rem;margin-top:6px;">{L("סט בדיקה של 22,270 מטופלים. מודל הבסיס זיהה רק 3 מכל 10 אסייתים שזקוקים לשיקום. FairRehab מזהה כ־7 מכל 10 בכל הגזעים.", "Test set of 22,270 patients. The baseline found only 3 in 10 Asian patients who needed rehab; FairRehab finds about 7 in 10 in every group.")}</p>
""", unsafe_allow_html=True)

    with st.container(border=True):
        section("🧪", L("השוואת חמש שיטות האיזון", "Comparing the five mitigation methods"))
        trs = "".join(
            f'<tr class="{"win" if i == len(COMPARE) - 1 else ""}"><td>{m}</td><td class="num">{a:.3f}</td>'
            f'<td class="num">{r:.3f}</td><td class="num">{e:.3f}</td><td class="num">{mn:.3f}</td></tr>'
            for i, (m, a, r, e, mn) in enumerate(COMPARE))
        st.markdown(f"""
<table class="cmp"><tr><th>{L("שיטה", "Method")}</th><th class="num">Accuracy</th><th class="num">Recall</th>
<th class="num">{L("פער EO (גזע)", "EO gap (race)")}</th><th class="num">{L("Recall מינימלי", "Min recall")}</th></tr>{trs}</table>
<p style="font-size:.8rem;margin-top:10px;">{L("שיטה 4 נותנת Recall מינימלי מעט גבוה יותר, אבל מחייבת לשאול כל מטופל על גזעו ולהחיל סף שונה לפי גזע. 2b משיגה תוצאה קרובה בלי להשתמש בגזע בזמן החיזוי.", "Method 4 reaches a slightly higher minimum recall, but it needs each patient's race and applies a different threshold per race. 2b gets close without using race at prediction time.")}</p>
""", unsafe_allow_html=True)

    st.markdown(f"""<div class="callout">⚠️ <b>{L("מגבלות ידועות", "Known limitations")}:</b>
{L("ה־Recall מתחת לגיל 50 נשאר נמוך (0.24), ולכן מטופלים צעירים צריכים בדיקה ידנית. התוויות שהמודל למד מהן הן החלטות רופאים מהעבר, ולא הצורך האמיתי בשיקום. הנתונים מארה״ב, 1999–2008.",
   "Recall under age 50 is still low (0.24), so young patients need a manual review. The labels are past clinician decisions, not true need. Data: US hospitals, 1999–2008.")}</div>""",
                unsafe_allow_html=True)

# ================================================================== TAB 3: about
with tab_about:
    with st.container(border=True):
        section("🎯", L("הבעיה", "The problem"))
        st.markdown(L(
            "ביום השחרור מבית החולים מחליטים אם מטופל ימשיך לשיקום או ישוחרר הביתה. מודל שלומד מהחלטות העבר "
            "לומד גם את ההטיות שבהן. במקרה שלנו, מודל רגיל **הגדיל** את פער ההפניה בין לבנים לאסייתים מפי 1.6 לפי 3.",
            "At discharge, the team decides whether a patient goes on to rehab or home. A model trained on past decisions "
            "learns their biases too: here, a standard model **widened** the referral gap between White and Asian patients "
            "from 1.6x to 3x."))
    with st.container(border=True):
        section("⚖️", L("הגדרת הוגנות", "Fairness definition"))
        st.markdown(L(
            "פספוס של מטופל שזקוק לשיקום (**FN**) חמור יותר מהפניה מיותרת (**FP**). לכן המדד המרכזי הוא "
            "**Equal Opportunity**: אותו Recall בכל הקבוצות. Demographic Parity ו־Disparate Impact מדווחים כמדדים משניים.",
            "Missing a patient who needs rehab (**FN**) is worse than an unnecessary referral (**FP**), so the main metric "
            "is **Equal Opportunity**: equal recall across groups. Demographic Parity and Disparate Impact are reported "
            "as secondary metrics."))
    with st.container(border=True):
        section("🧠", L("המודל", "The model"))
        st.markdown(L(
            "רגרסיה לוגיסטית שאומנה עם **משקלות בפונקציית ההפסד**: טעות על צירוף נדיר של גזע ותוצאה \"עולה\" יותר. "
            "הגזע משמש **רק לחישוב המשקלות באימון**, ואינו קלט של המערכת. נבחר מתוך 5 שיטות, לפני, במהלך ואחרי האימון.",
            "Logistic regression trained with a **re-weighted loss**: errors on rare race × outcome groups cost more. "
            "Race is used **only for the training weights** and is not an input. Chosen out of 5 pre-, in- and "
            "post-processing methods."))
    with st.container(border=True):
        section("🗂️", L("הנתונים", "Data"))
        st.markdown(L(
            "המאגר הציבורי [Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296) של UCI. אחרי הסינון נשארו "
            "89,080 מטופלים מ־130 בתי חולים בשנים 1999–2008, ו־32.4% מהם הופנו להמשך טיפול. "
            "התכונות הרגישות: גזע, גיל ומגדר.",
            "[Diabetes 130-US Hospitals](https://archive.ics.uci.edu/dataset/296) (UCI): 89,080 patients from 130 "
            "hospitals (1999–2008), 32.4% referred to continued care. Protected attributes: race, age, gender."))

st.markdown(f'<div class="foot">FairRehab · {L("פרויקט סיום בקורס אתיקה יישומית בפיתוח מערכות AI", "Final project, Applied Ethics in AI System Development")}</div>',
            unsafe_allow_html=True)
