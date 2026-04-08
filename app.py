"""
Sleep Quality Predictor — Streamlit App
========================================
Run with:
    streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sleep Quality Predictor",
    page_icon="🌙",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: #0d1117;
        color: #e2e8f0;
    }

    /* ── Hide default streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding: 2.5rem 2rem 4rem; max-width: 720px; }

    /* ── Hero header ── */
    .hero {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
    }
    .hero-icon {
        font-size: 3rem;
        display: block;
        margin-bottom: 0.5rem;
    }
    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2.4rem;
        font-weight: 400;
        color: #f0f4ff;
        margin: 0 0 0.5rem;
    }
    .hero p {
        color: #94a3b8;
        font-size: 1rem;
        font-weight: 300;
        margin: 0;
    }

    /* ── Section labels ── */
    .section-label {
        font-size: 0.7rem;
        font-weight: 500;
        letter-spacing: 0.12em;
        color: #64748b;
        text-transform: uppercase;
        margin: 2rem 0 0.75rem;
        border-bottom: 1px solid #1e2940;
        padding-bottom: 0.4rem;
    }

    /* ── Slider tweaks ── */
    .stSlider > div > div > div > div { background: #3b82f6 !important; }

    /* ── Select box ── */
    .stSelectbox > div > div {
        background: #131c2e !important;
        border: 1px solid #1e2940 !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }

    /* ── Predict button ── */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #6366f1);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2.5rem;
        font-size: 1rem;
        font-weight: 500;
        width: 100%;
        margin-top: 1rem;
        transition: opacity 0.2s;
        letter-spacing: 0.02em;
    }
    .stButton > button:hover { opacity: 0.88; border: none; }

    /* ── Result card ── */
    .result-card {
        background: #131c2e;
        border: 1px solid #1e2940;
        border-radius: 16px;
        padding: 2rem;
        margin-top: 1.5rem;
    }
    .result-score-row {
        display: flex;
        align-items: flex-end;
        gap: 0.75rem;
        margin-bottom: 0.5rem;
    }
    .score-number {
        font-family: 'DM Serif Display', serif;
        font-size: 4.5rem;
        line-height: 1;
        font-weight: 400;
    }
    .score-denom {
        font-size: 1.1rem;
        color: #64748b;
        padding-bottom: 0.6rem;
    }
    .verdict-badge {
        display: inline-block;
        padding: 0.25rem 0.9rem;
        border-radius: 99px;
        font-size: 0.8rem;
        font-weight: 500;
        letter-spacing: 0.06em;
        margin-bottom: 0.6rem;
    }
    .verdict-desc {
        color: #94a3b8;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    /* ── Score bar ── */
    .bar-outer {
        background: #1e2940;
        border-radius: 8px;
        height: 10px;
        margin: 1.25rem 0;
        overflow: hidden;
    }
    .bar-inner {
        height: 100%;
        border-radius: 8px;
        transition: width 0.6s ease;
    }

    /* ── Factor grid ── */
    .factor-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 10px;
        margin-top: 1.25rem;
    }
    .factor-item {
        background: #0d1117;
        border: 1px solid #1e2940;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
    .factor-name  { font-size: 0.7rem; color: #64748b; margin-bottom: 3px; }
    .factor-value { font-size: 0.95rem; font-weight: 500; color: #e2e8f0; }
    .factor-tag   { font-size: 0.7rem; margin-top: 4px; }

    /* ── Tip box ── */
    .tip-box {
        background: #0f1e35;
        border-left: 3px solid #3b82f6;
        border-radius: 0 10px 10px 0;
        padding: 0.9rem 1.1rem;
        margin-top: 1.2rem;
        font-size: 0.88rem;
        color: #93c5fd;
        line-height: 1.6;
    }

    /* ── Model info expander ── */
    .streamlit-expanderHeader {
        background: #131c2e !important;
        border: 1px solid #1e2940 !important;
        border-radius: 10px !important;
        color: #94a3b8 !important;
        font-size: 0.85rem !important;
    }

    /* ── Metric row ── */
    .metric-row {
        display: flex;
        gap: 10px;
        margin-top: 0.75rem;
    }
    .metric-chip {
        background: #0d1117;
        border: 1px solid #1e2940;
        border-radius: 8px;
        padding: 0.5rem 0.9rem;
        font-size: 0.8rem;
        color: #94a3b8;
    }
    .metric-chip span { color: #60a5fa; font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ── Model loading ──────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    model_path    = Path("model.pkl")
    encoders_path = Path("encoders.json")

    if not model_path.exists() or not encoders_path.exists():
        return None, None

    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(encoders_path) as f:
        encoders = json.load(f)
    return model, encoders


model, encoders = load_model()

# ── Helper functions ───────────────────────────────────────────────────────────

SCORE_LEVELS = [
    (8.5, "#22c55e", "Excellent",   "Your lifestyle strongly supports deep, restorative sleep.",    "#052e16", "#86efac"),
    (7.5, "#4ade80", "Very good",   "Solid sleep habits — minor tweaks could perfect it.",          "#052e16", "#86efac"),
    (6.5, "#facc15", "Good",        "Above-average sleep. A few habits are worth addressing.",      "#1c1917", "#fef08a"),
    (5.5, "#fb923c", "Fair",        "Several factors are noticeably disrupting your sleep.",        "#1c0700", "#fed7aa"),
    (4.5, "#f87171", "Poor",        "Your current habits are significantly affecting sleep health.", "#1c0700", "#fecaca"),
    (0,   "#ef4444", "Very poor",   "Multiple major factors are harming your sleep quality.",       "#1c0000", "#fecaca"),
]

def get_level(score):
    for threshold, color, label, desc, bg, text in SCORE_LEVELS:
        if score >= threshold:
            return color, label, desc, bg, text
    return SCORE_LEVELS[-1][1], SCORE_LEVELS[-1][2], SCORE_LEVELS[-1][3], SCORE_LEVELS[-1][4], SCORE_LEVELS[-1][5]


def get_tip(stress, sleep, activity, hr, steps):
    if stress >= 7:
        return "💡 Your stress level is the biggest drag on your score. Try meditation, journaling, or a short wind-down routine before bed."
    if sleep < 6:
        return "💡 Increasing sleep duration by even 30–45 minutes could significantly boost your score. Aim for 7–8 hours consistently."
    if activity < 20:
        return "💡 Even a 20-minute daily walk can meaningfully improve sleep quality. Regular movement helps regulate your sleep cycle."
    if hr > 80:
        return "💡 A high resting heart rate can fragment sleep. Regular cardio exercise over a few weeks helps bring it down."
    if steps < 4000:
        return "💡 Low daily step count is linked to poorer sleep. Try to hit at least 6,000 steps on most days."
    return "💡 You are on the right track! The most impactful thing now is keeping a consistent sleep and wake time — even on weekends."


def make_prediction(age, sleep, activity, stress, hr, steps, sys_bp, dia_bp,
                    gender_str, occ_str, bmi_str):
    gender_enc = encoders["gender"].index(gender_str)
    occ_enc    = encoders["occupation"].index(occ_str)
    bmi_enc    = encoders["bmi"].index(bmi_str)

    X = pd.DataFrame([{
        "Age": age,
        "Sleep Duration": sleep,
        "Physical Activity Level": activity,
        "Stress Level": stress,
        "Heart Rate": hr,
        "Daily Steps": steps,
        "Systolic BP": sys_bp,
        "Diastolic BP": dia_bp,
        "Gender_enc": gender_enc,
        "Occupation_enc": occ_enc,
        "BMI_enc": bmi_enc,
    }])

    raw = model.predict(X)[0]
    return round(float(np.clip(raw, 1, 10)), 1)


# ── UI ─────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <span class="hero-icon">🌙</span>
  <h1>Sleep Quality Predictor</h1>
  <p>Enter your lifestyle details to receive a personalised sleep quality score</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error(
        "⚠️  Model not found. Please run `python train_model.py` first, "
        "then restart the app.",
        icon="🚨",
    )
    st.stop()

# ── Input form ──────────────────────────────────────────────────────────────

st.markdown('<div class="section-label">Daily habits</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    sleep = st.slider("Sleep duration (hours)", 4.0, 10.0, 7.0, 0.5,
                      help="Average hours of sleep per night")
    activity = st.slider("Physical activity (min/day)", 0, 120, 45, 5,
                         help="Minutes of moderate physical activity daily")
    hr = st.slider("Resting heart rate (bpm)", 50, 100, 70, 1)

with col2:
    stress = st.slider("Stress level", 1, 10, 5, 1,
                       help="1 = very low stress, 10 = extremely stressed")
    steps = st.slider("Daily steps", 1000, 15000, 6000, 500)
    age = st.slider("Age", 18, 70, 30, 1)

st.markdown('<div class="section-label">Health metrics</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    sys_bp = st.slider("Systolic blood pressure (mmHg)", 90, 160, 120, 1)
with col4:
    dia_bp = st.slider("Diastolic blood pressure (mmHg)", 60, 100, 80, 1)

st.markdown('<div class="section-label">About you</div>', unsafe_allow_html=True)

col5, col6, col7 = st.columns(3)
with col5:
    gender = st.selectbox("Gender", sorted(encoders["gender"]))
with col6:
    bmi = st.selectbox("BMI category", sorted(encoders["bmi"]))
with col7:
    occupation = st.selectbox("Occupation", sorted(encoders["occupation"]))

predict_btn = st.button("Predict sleep quality →")

# ── Result ─────────────────────────────────────────────────────────────────────

if predict_btn:
    score = make_prediction(
        age, sleep, activity, stress, hr, steps,
        sys_bp, dia_bp, gender, occupation, bmi,
    )

    color, label, desc, badge_bg, badge_text = get_level(score)
    pct = int(score / 10 * 100)
    tip = get_tip(stress, sleep, activity, hr, steps)

    # Factor analysis
    factors = [
        ("Sleep duration",    f"{sleep:.1f} hrs",   sleep >= 7,     "positive" if sleep >= 7 else "reducing"),
        ("Stress level",      f"{stress}/10",        stress <= 4,    "positive" if stress <= 4 else "reducing"),
        ("Physical activity", f"{activity} min",     activity >= 45, "positive" if activity >= 45 else "reducing"),
        ("Daily steps",       f"{steps:,}",          steps >= 6000,  "positive" if steps >= 6000 else "reducing"),
        ("Heart rate",        f"{hr} bpm",           hr <= 72,       "positive" if hr <= 72 else "reducing"),
        ("BMI",               bmi,                   bmi in ("Normal", "Normal Weight"),
                                                    "positive" if bmi in ("Normal", "Normal Weight") else "reducing"),
    ]

    factor_html = "".join(
        f"""<div class="factor-item">
              <div class="factor-name">{name}</div>
              <div class="factor-value">{val}</div>
              <div class="factor-tag" style="color:{'#4ade80' if good else '#f87171'}">
                {'▲ helps' if good else '▼ reduces'}
              </div>
            </div>"""
        for name, val, good, _ in factors
    )

    st.markdown(f"""
    <div class="result-card">
      <div class="result-score-row">
        <span class="score-number" style="color:{color}">{score}</span>
        <span class="score-denom">/ 10</span>
      </div>

      <div class="verdict-badge" style="background:{badge_bg}; color:{badge_text}">
        {label.upper()}
      </div>
      <div class="verdict-desc">{desc}</div>

      <div class="bar-outer">
        <div class="bar-inner" style="width:{pct}%; background:{color};"></div>
      </div>

      <div style="font-size:0.72rem; color:#475569; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:0.5rem;">
        Factor breakdown
      </div>
      <div class="factor-grid">{factor_html}</div>

      <div class="tip-box">{tip}</div>
    </div>
    """, unsafe_allow_html=True)

# ── Model info ─────────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("About this model"):
    st.markdown("""
    **Algorithm:** Gradient Boosting Regressor (scikit-learn)

    **Top features by importance:**
    | Feature | Importance |
    |---|---|
    | Sleep duration | ~47% |
    | Stress level | ~23% |
    | Physical activity | ~8% |
    | Heart rate | ~7% |
    | Daily steps | ~6% |

    **How to improve accuracy:**
    Download the real dataset from
    [Kaggle — Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset),
    place it in this folder, then open `train_model.py` and set `USE_REAL_DATA = True` before re-running it.
    """)
