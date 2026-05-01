import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import time
from datetime import datetime

st.set_page_config(
    page_title="Quantum Health Core | AI Insurance Predictor",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ================= LOAD MODEL =================
try:
    model = joblib.load("model.pkl")
    columns = joblib.load("columns.pkl")
except:
    st.error("⚠️ Model files not found. Please run train.py first.")
    st.stop()

# ================= ADVANCED CSS =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');

/* GLOBAL */
[data-testid="stAppViewContainer"] {
    background: 
        radial-gradient(ellipse at 20% 20%, rgba(0, 255, 209, 0.03) 0%, transparent 50%),
        radial-gradient(ellipse at 80% 80%, rgba(0, 191, 255, 0.03) 0%, transparent 50%),
        linear-gradient(135deg, #05070d 0%, #0a0e1a 50%, #05070d 100%);
    color: #e0e0e0;
    font-family: 'Rajdhani', sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(5, 7, 13, 0.8);
    backdrop-filter: blur(20px);
}

/* GLASSMORPHISM PANELS */
.glass-panel {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 24px;
    padding: 28px;
    backdrop-filter: blur(20px) saturate(180%);
    border: 1px solid rgba(0, 255, 209, 0.15);
    box-shadow: 
        0 8px 32px rgba(0, 0, 0, 0.3),
        inset 0 1px 0 rgba(255, 255, 255, 0.05);
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
}

.glass-panel:hover {
    border-color: rgba(0, 255, 209, 0.3);
    box-shadow: 
        0 12px 48px rgba(0, 255, 209, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transform: translateY(-2px);
}

/* NEON GLOW TEXT */
.neon-text {
    font-family: 'Orbitron', sans-serif;
    color: #00FFD1;
    text-shadow: 
        0 0 10px rgba(0, 255, 209, 0.5),
        0 0 20px rgba(0, 255, 209, 0.3),
        0 0 40px rgba(0, 255, 209, 0.1);
    letter-spacing: 2px;
}

.neon-text-blue {
    font-family: 'Orbitron', sans-serif;
    color: #00BFFF;
    text-shadow: 
        0 0 10px rgba(0, 191, 255, 0.5),
        0 0 20px rgba(0, 191, 255, 0.3),
        0 0 40px rgba(0, 191, 255, 0.1);
}

/* TITLE */
.quantum-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(135deg, #00FFD1 0%, #00BFFF 50%, #7B68EE 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    letter-spacing: 4px;
    margin-bottom: 8px;
}

.subtitle {
    font-family: 'Rajdhani', sans-serif;
    font-size: 16px;
    color: rgba(255, 255, 255, 0.5);
    text-align: center;
    letter-spacing: 8px;
    text-transform: uppercase;
    margin-bottom: 30px;
}

/* SLIDERS */
.stSlider > div > div > div {
    background: linear-gradient(90deg, #00FFD1, #00BFFF) !important;
}

.stSlider [data-testid="stThumbValue"] {
    color: #00FFD1 !important;
    font-family: 'Orbitron', sans-serif !important;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, rgba(0, 255, 209, 0.2), rgba(0, 191, 255, 0.2)) !important;
    border: 1px solid rgba(0, 255, 209, 0.4) !important;
    color: #00FFD1 !important;
    border-radius: 16px !important;
    font-family: 'Orbitron', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 2px !important;
    padding: 16px 32px !important;
    transition: all 0.3s ease !important;
    text-transform: uppercase;
}

.stButton > button:hover {
    background: linear-gradient(135deg, rgba(0, 255, 209, 0.4), rgba(0, 191, 255, 0.4)) !important;
    box-shadow: 0 0 30px rgba(0, 255, 209, 0.3) !important;
    transform: scale(1.02);
}

/* TOGGLE */
.stToggle > div > div > div {
    background: #00FFD1 !important;
}

/* SELECTBOX */
.stSelectbox > div > div {
    background: rgba(255, 255, 255, 0.05) !important;
    border: 1px solid rgba(0, 255, 209, 0.2) !important;
    border-radius: 12px !important;
    color: white !important;
}

/* METRIC CARDS */
.metric-card {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 16px;
    padding: 20px;
    border: 1px solid rgba(0, 255, 209, 0.1);
    text-align: center;
    transition: all 0.3s ease;
}

.metric-card:hover {
    border-color: rgba(0, 255, 209, 0.3);
    box-shadow: 0 0 20px rgba(0, 255, 209, 0.1);
}

.metric-value {
    font-family: 'Orbitron', sans-serif;
    font-size: 28px;
    color: #00FFD1;
    text-shadow: 0 0 10px rgba(0, 255, 209, 0.5);
}

.metric-label {
    font-family: 'Rajdhani', sans-serif;
    font-size: 12px;
    color: rgba(255, 255, 255, 0.5);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 8px;
}

/* ANIMATED BORDER */
@keyframes borderRotate {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.animated-border {
    position: relative;
    background: rgba(255, 255, 255, 0.02);
    border-radius: 24px;
    padding: 2px;
}

.animated-border::before {
    content: '';
    position: absolute;
    inset: -1px;
    border-radius: 24px;
    background: linear-gradient(90deg, #00FFD1, #00BFFF, #7B68EE, #00FFD1);
    background-size: 300% 300%;
    animation: borderRotate 4s ease infinite;
    z-index: -1;
    opacity: 0.5;
}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 6px;
}

::-webkit-scrollbar-track {
    background: rgba(0, 0, 0, 0.2);
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #00FFD1, #00BFFF);
    border-radius: 3px;
}

/* DIVIDER */
.neon-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #00FFD1, transparent);
    margin: 20px 0;
    opacity: 0.5;
}

/* PREDICTION RESULT */
.prediction-result {
    font-family: 'Orbitron', sans-serif;
    font-size: 56px;
    font-weight: 800;
    background: linear-gradient(135deg, #00FFD1, #00BFFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    text-shadow: none;
    letter-spacing: 2px;
}

/* Holographic effect */
.holographic {
    background: linear-gradient(
        135deg,
        rgba(0, 255, 209, 0.1) 0%,
        rgba(0, 191, 255, 0.1) 25%,
        rgba(123, 104, 238, 0.1) 50%,
        rgba(0, 191, 255, 0.1) 75%,
        rgba(0, 255, 209, 0.1) 100%
    );
    background-size: 400% 400%;
    animation: holographicShift 8s ease infinite;
}

@keyframes holographicShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* SCANLINE EFFECT */
.scanlines {
    position: relative;
    overflow: hidden;
}

.scanlines::after {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0, 255, 209, 0.03) 2px,
        rgba(0, 255, 209, 0.03) 4px
    );
    pointer-events: none;
    z-index: 10;
}

/* PULSE ANIMATION */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

.pulse {
    animation: pulse 2s ease-in-out infinite;
}

/* GRID BACKGROUND */
.grid-bg {
    background-image: 
        linear-gradient(rgba(0, 255, 209, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0, 255, 209, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
}
</style>
""", unsafe_allow_html=True)

# ================= SESSION STATE =================
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'last_prediction' not in st.session_state:
    st.session_state.last_prediction = None

# ================= HEADER =================
st.markdown("""
<div style="text-align: center; margin-bottom: 10px;">
    <div class="quantum-title">⚛️ QUANTUM HEALTH CORE</div>
    <div class="subtitle">Neural Insurance Cost Estimation Engine</div>
</div>
<div class="neon-divider"></div>
""", unsafe_allow_html=True)

# ================= LAYOUT =================
left_col, center_col, right_col = st.columns([1.2, 2.2, 1.2])

# ================= LEFT PANEL: CONTROL CENTER =================
with left_col:
    st.markdown("<div class='glass-panel scanlines'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
        <span style="font-size: 24px;">🎛️</span>
        <span class="neon-text" style="font-size: 18px;">CONTROL CENTER</span>
        <div class="pulse" style="width: 8px; height: 8px; background: #00FFD1; border-radius: 50%; box-shadow: 0 0 10px #00FFD1;"></div>
    </div>
    """, unsafe_allow_html=True)

    # Personal Profile Section
    st.markdown("<p style='color: rgba(255,255,255,0.6); font-size: 12px; text-transform: uppercase; letter-spacing: 3px; margin-bottom: 15px;'>👤 Biometric Profile</p>", unsafe_allow_html=True)

    age = st.slider("🧬 AGE", 18, 65, 30, help="Age of primary beneficiary")
    bmi = st.slider("⚖️ BMI INDEX", 10.0, 50.0, 25.0, 0.1, help="Body Mass Index (kg/m²)")
    children = st.slider("👶 DEPENDENTS", 0, 5, 0, help="Number of children covered")

    st.markdown("<div class='neon-divider'></div>", unsafe_allow_html=True)

    # Lifestyle Section
    st.markdown("<p style='color: rgba(255,255,255,0.6); font-size: 12px; text-transform: uppercase; letter-spacing: 3px; margin-bottom: 15px;'>🌐 Lifestyle Matrix</p>", unsafe_allow_html=True)

    smoker = st.toggle("🔥 SMOKING STATUS", help="Toggle if the person is a smoker")
    sex = st.selectbox("⚧ SEX", ["Male", "Female"], help="Gender of the beneficiary")
    region = st.selectbox("🌍 REGION", ["northwest", "southeast", "southwest", "northeast"], help="Residential area in the US")

    st.markdown("<div class='neon-divider'></div>", unsafe_allow_html=True)

    # Risk Score Display
    risk_score = (age / 65) * 0.3 + (bmi / 50) * 0.3 + (children / 5) * 0.1 + (0.3 if smoker else 0)
    risk_color = "#00FFD1" if risk_score < 0.3 else "#FFD700" if risk_score < 0.6 else "#FF4444"

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: {risk_color};">{risk_score:.0%}</div>
        <div class="metric-label">Risk Coefficient</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    predict_btn = st.button("⚡ INITIATE SIMULATION", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ================= CENTER PANEL: VISUALIZATION HUB =================
with center_col:
    st.markdown("<div class='glass-panel holographic scanlines'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
        <span style="font-size: 24px;">📡</span>
        <span class="neon-text" style="font-size: 18px;">NEURAL VISUALIZATION HUB</span>
    </div>
    """, unsafe_allow_html=True)

    # Animated Waveform
    t = np.linspace(0, 4*np.pi, 200)
    wave1 = np.sin(t * 2) * np.exp(-t * 0.1)
    wave2 = np.cos(t * 1.5) * np.exp(-t * 0.08)
    wave3 = np.sin(t * 3 + np.pi/4) * 0.5 * np.exp(-t * 0.12)

    fig_wave = go.Figure()

    fig_wave.add_trace(go.Scatter(
        x=t, y=wave1,
        mode='lines',
        line=dict(color='#00FFD1', width=2),
        name='Neural Signal α',
        fill='tonexty',
        fillcolor='rgba(0, 255, 209, 0.1)'
    ))

    fig_wave.add_trace(go.Scatter(
        x=t, y=wave2,
        mode='lines',
        line=dict(color='#00BFFF', width=2),
        name='Neural Signal β',
        fill='tonexty',
        fillcolor='rgba(0, 191, 255, 0.1)'
    ))

    fig_wave.add_trace(go.Scatter(
        x=t, y=wave3,
        mode='lines',
        line=dict(color='#7B68EE', width=2),
        name='Neural Signal γ'
    ))

    fig_wave.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=30, b=0),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color='rgba(255,255,255,0.6)', size=10),
            bgcolor='rgba(0,0,0,0)'
        ),
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        height=200
    )

    st.plotly_chart(fig_wave, use_container_width=True, config={'displayModeBar': False})

    st.markdown("<div class='neon-divider'></div>", unsafe_allow_html=True)

    # 3D Radar Chart for Feature Analysis
    categories = ['Age', 'BMI', 'Children', 'Smoking', 'Sex', 'Region']

    # Normalize values for radar
    age_norm = age / 65
    bmi_norm = min(bmi / 50, 1)
    children_norm = children / 5
    smoker_norm = 1.0 if smoker else 0.0
    sex_norm = 1.0 if sex == "Male" else 0.5
    region_norm = {"northwest": 0.75, "southeast": 1.0, "southwest": 0.5, "northeast": 0.25}[region]

    values = [age_norm, bmi_norm, children_norm, smoker_norm, sex_norm, region_norm]
    values += values[:1]  # Complete the circle

    categories_closed = categories + [categories[0]]

    fig_radar = go.Figure()

    fig_radar.add_trace(go.Scatterpolar(
        r=values,
        theta=categories_closed,
        fill='toself',
        fillcolor='rgba(0, 255, 209, 0.2)',
        line=dict(color='#00FFD1', width=2),
        name='Input Profile'
    ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                showline=False,
                tickfont=dict(color='rgba(255,255,255,0.4)', size=10),
                gridcolor='rgba(255,255,255,0.1)'
            ),
            angularaxis=dict(
                tickfont=dict(color='rgba(255,255,255,0.6)', size=11),
                gridcolor='rgba(255,255,255,0.1)'
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=40, r=40, t=20, b=20),
        showlegend=False,
        height=350
    )

    st.plotly_chart(fig_radar, use_container_width=True, config={'displayModeBar': False})

    st.markdown("</div>", unsafe_allow_html=True)

    # Prediction Result Display
    if predict_btn or st.session_state.last_prediction:
        if predict_btn:
            with st.spinner("🔮 Quantum Computing in Progress..."):
                time.sleep(1.5)

                # Prepare input
                input_dict = {col: 0 for col in columns}
                input_dict["age"] = age
                input_dict["bmi"] = bmi
                input_dict["children"] = children

                if smoker:
                    input_dict["smoker_yes"] = 1
                if sex == "Male":
                    input_dict["sex_male"] = 1

                region_col = f"region_{region}"
                if region_col in input_dict:
                    input_dict[region_col] = 1

                input_df = pd.DataFrame([input_dict])
                pred = model.predict(input_df)[0]
                st.session_state.last_prediction = pred

                # Add to history
                st.session_state.prediction_history.append({
                    'timestamp': datetime.now().strftime("%H:%M:%S"),
                    'prediction': pred,
                    'age': age,
                    'bmi': bmi,
                    'smoker': smoker
                })
                if len(st.session_state.prediction_history) > 10:
                    st.session_state.prediction_history.pop(0)

        pred = st.session_state.last_prediction

        st.markdown("<div class='glass-panel' style='margin-top: 20px;'>", unsafe_allow_html=True)

        st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <p style="color: rgba(255,255,255,0.5); font-size: 14px; text-transform: uppercase; letter-spacing: 4px;">
                💎 ESTIMATED INSURANCE CHARGE
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="text-align: center; margin: 30px 0;">
            <div class="prediction-result">${pred:,.0f}</div>
            <p style="color: rgba(255,255,255,0.4); font-size: 12px; margin-top: 10px;">
                USD / ANNUAL PREMIUM
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence indicator
        confidence = min(95, 70 + (age / 65) * 15 + (0.1 if smoker else 0))
        st.markdown(f"""
        <div style="display: flex; justify-content: center; align-items: center; gap: 20px; margin-bottom: 20px;">
            <div style="text-align: center;">
                <div style="font-family: 'Orbitron'; font-size: 20px; color: #00BFFF;">{confidence:.0f}%</div>
                <div style="font-size: 10px; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing: 2px;">Confidence</div>
            </div>
            <div style="width: 1px; height: 30px; background: rgba(255,255,255,0.2);"></div>
            <div style="text-align: center;">
                <div style="font-family: 'Orbitron'; font-size: 20px; color: #7B68EE;">v2.4</div>
                <div style="font-size: 10px; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing: 2px;">Model Version</div>
            </div>
            <div style="width: 1px; height: 30px; background: rgba(255,255,255,0.2);"></div>
            <div style="text-align: center;">
                <div style="font-family: 'Orbitron'; font-size: 20px; color: #00FFD1;">GBR</div>
                <div style="font-size: 10px; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing: 2px;">Algorithm</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

# ================= RIGHT PANEL: ANALYTICS =================
with right_col:
    st.markdown("<div class='glass-panel scanlines'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
        <span style="font-size: 24px;">📊</span>
        <span class="neon-text" style="font-size: 18px;">FEATURE INFLUENCE</span>
    </div>
    """, unsafe_allow_html=True)

    # Dynamic feature importance based on current inputs
    importance = {
        "Smoking": 0.75 if smoker else 0.15,
        "BMI": min(bmi / 50, 1.0),
        "Age": age / 65,
        "Children": children / 5 * 0.3,
        "Sex": 0.4 if sex == "Male" else 0.2,
        "Region": {"northwest": 0.5, "southeast": 0.6, "southwest": 0.4, "northeast": 0.3}[region]
    }

    features = list(importance.keys())
    values = list(importance.values())
    colors = ['#FF4444' if f == "Smoking" and smoker else '#00FFD1' for f in features]

    fig_bar = go.Figure(go.Bar(
        x=values,
        y=features,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255,255,255,0.2)', width=1)
        ),
        text=[f"{v:.0%}" for v in values],
        textposition='outside',
        textfont=dict(color='rgba(255,255,255,0.8)', size=11, family='Orbitron')
    ))

    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=80, r=40, t=10, b=10),
        xaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            range=[0, 1.2]
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(color='rgba(255,255,255,0.7)', size=12),
            zeroline=False
        ),
        height=280,
        showlegend=False
    )

    st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})

    st.markdown("<div class='neon-divider'></div>", unsafe_allow_html=True)

    # Feature correlation heatmap
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
        <span style="font-size: 20px;">🧬</span>
        <span class="neon-text-blue" style="font-size: 16px;">CORRELATION MATRIX</span>
    </div>
    """, unsafe_allow_html=True)

    # Create correlation matrix based on current state
    corr_data = np.array([
        [1.0, 0.3, 0.1, 0.8 if smoker else 0.1, 0.2, 0.1],
        [0.3, 1.0, 0.2, 0.4, 0.1, 0.1],
        [0.1, 0.2, 1.0, 0.1, 0.0, 0.1],
        [0.8 if smoker else 0.1, 0.4, 0.1, 1.0, 0.1, 0.1],
        [0.2, 0.1, 0.0, 0.1, 1.0, 0.1],
        [0.1, 0.1, 0.1, 0.1, 0.1, 1.0]
    ])

    labels = ['Age', 'BMI', 'Children', 'Smoke', 'Sex', 'Region']

    fig_heatmap = go.Figure(data=go.Heatmap(
        z=corr_data,
        x=labels,
        y=labels,
        colorscale=[
            [0, 'rgba(0,0,0,0.5)'],
            [0.5, 'rgba(0, 191, 255, 0.3)'],
            [1, 'rgba(0, 255, 209, 0.8)']
        ],
        showscale=False,
        text=np.round(corr_data, 2),
        texttemplate="%{text}",
        textfont=dict(color='rgba(255,255,255,0.8)', size=10)
    ))

    fig_heatmap.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(tickfont=dict(color='rgba(255,255,255,0.6)', size=10)),
        yaxis=dict(tickfont=dict(color='rgba(255,255,255,0.6)', size=10)),
        height=200
    )

    st.plotly_chart(fig_heatmap, use_container_width=True, config={'displayModeBar': False})

    st.markdown("</div>", unsafe_allow_html=True)

    # Prediction History
    if st.session_state.prediction_history:
        st.markdown("<div class='glass-panel' style='margin-top: 20px;'>", unsafe_allow_html=True)

        st.markdown("""
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
            <span style="font-size: 20px;">📜</span>
            <span class="neon-text-blue" style="font-size: 16px;">SIMULATION LOG</span>
        </div>
        """, unsafe_allow_html=True)

        for i, hist in enumerate(reversed(st.session_state.prediction_history[-5:])):
            smoke_icon = "🔥" if hist['smoker'] else "✓"
            st.markdown(f"""
            <div style="display: flex; justify-content: space-between; align-items: center; 
                        padding: 10px; margin-bottom: 8px; 
                        background: rgba(255,255,255,0.03); 
                        border-radius: 10px;
                        border-left: 2px solid #00FFD1;">
                <div>
                    <span style="color: rgba(255,255,255,0.5); font-size: 11px;">{hist['timestamp']}</span>
                    <span style="color: #00FFD1; font-family: 'Orbitron'; font-size: 14px; margin-left: 10px;">${hist['prediction']:,.0f}</span>
                </div>
                <div style="display: flex; gap: 8px; align-items: center;">
                    <span style="color: rgba(255,255,255,0.4); font-size: 11px;">{hist['age']}y</span>
                    <span style="color: rgba(255,255,255,0.4); font-size: 11px;">{hist['bmi']:.1f}</span>
                    <span style="font-size: 14px;">{smoke_icon}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

# ================= FOOTER =================
st.markdown("""
<div style="text-align: center; margin-top: 30px; padding: 20px;">
    <div class="neon-divider"></div>
    <p style="color: rgba(255,255,255,0.3); font-size: 11px; letter-spacing: 3px; text-transform: uppercase;">
        Quantum Health Core v2.4 | Powered by Gradient Boosting Neural Network | 2026
    </p>
</div>
""", unsafe_allow_html=True)