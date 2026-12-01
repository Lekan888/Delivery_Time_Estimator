
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="BiteRoute | Delivery Time Estimator",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "delivery_time_random_forest.pkl"

# ----------------------------- Theme -----------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

with st.sidebar:
    st.markdown("## 🛵 BiteRoute")
    st.caption("DELIVERY INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Estimate delivery", "Model performance", "About project"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("**Appearance**")
    st.radio("Theme", ["Light", "Dark"], key="theme", horizontal=True, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Academic machine-learning demonstration")
    st.caption("Powered by a trained Random Forest model")

# CSS theme variables and visual system
if st.session_state.theme == "Dark":
    bg = "#111827"; panel = "#1F2937"; panel2 = "#273449"; text = "#F9FAFB"
    muted = "#AAB6C5"; border = "#374151"; input_bg = "#111827"
else:
    bg = "#FFF9F2"; panel = "#FFFFFF"; panel2 = "#FFF0E2"; text = "#24201D"
    muted = "#746B64"; border = "#F0E3D6"; input_bg = "#FFFFFF"

st.markdown(f"""
<style>
    :root {{ color-scheme: {'dark' if st.session_state.theme == 'Dark' else 'light'}; }}
    .stApp {{ background: {bg}; color: {text}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background: {panel}; border-right: 1px solid {border}; }}
    [data-testid="stSidebar"] * {{ color: {text}; }}
    .block-container {{ max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }}
    h1, h2, h3, p, label, .stMarkdown {{ color: {text}; }}
    .muted {{ color: {muted}; }}
    .hero {{
        background: linear-gradient(115deg, #F97316 0%, #EA580C 54%, #C2410C 100%);
        border-radius: 26px; padding: 34px 38px; color: white; margin-bottom: 24px;
        box-shadow: 0 14px 35px rgba(194,65,12,.18);
    }}
    .hero h1 {{ color: white; font-size: clamp(2rem, 4vw, 3.15rem); margin: 0 0 8px 0; line-height: 1.08; }}
    .hero p {{ color: #FFF7ED; font-size: 1.05rem; margin: 0; max-width: 720px; }}
    .eyebrow {{ text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 800; color: #FFEDD5; margin-bottom: 12px; }}
    .card {{
        background: {panel}; border: 1px solid {border}; border-radius: 20px;
        padding: 22px 24px; height: 100%; box-shadow: 0 5px 18px rgba(60,40,20,.035);
    }}
    .card-kicker {{ color: {muted}; font-size: .78rem; text-transform: uppercase; letter-spacing: .09em; font-weight: 700; }}
    .card-value {{ font-size: 2rem; font-weight: 800; color: {text}; margin: 5px 0 2px; }}
    .card-note {{ color: {muted}; font-size: .85rem; }}
    .section-title {{ font-size: 1.45rem; font-weight: 800; margin: 1.2rem 0 .25rem; }}
    .section-sub {{ color: {muted}; margin-bottom: 1rem; }}
    .result {{
        background: linear-gradient(135deg, #FFF1E6, #FFEDD5); border: 1px solid #FED7AA;
        border-radius: 22px; padding: 28px; color: #7C2D12; margin-top: 18px;
    }}
    .result-label {{ color: #9A3412; font-weight: 800; text-transform: uppercase; letter-spacing: .1em; font-size: .78rem; }}
    .result-number {{ color: #7C2D12; font-size: clamp(2.5rem, 6vw, 4rem); font-weight: 900; line-height: 1.1; margin: 8px 0; }}
    .result-copy {{ color: #9A3412; }}
    div[data-testid="stForm"] {{ background: {panel}; border: 1px solid {border}; border-radius: 20px; padding: 22px; }}
    div[data-testid="stMetric"] {{ background: {panel}; border: 1px solid {border}; border-radius: 16px; padding: 16px; }}
    .stButton > button, .stFormSubmitButton > button {{
        background: #EA580C; color: white; border: 0; border-radius: 12px;
        padding: .72rem 1.2rem; font-weight: 800; min-height: 3rem;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{ background: #C2410C; color: white; border: 0; }}
    [data-baseweb="input"], [data-baseweb="select"] > div {{ background: {input_bg}; }}
    .footnote {{ color: {muted}; font-size: .82rem; }}
    @media (max-width: 700px) {{
        .block-container {{ padding: 1rem .8rem 2rem; }}
        .hero {{ padding: 25px 22px; border-radius: 20px; }}
        .card {{ padding: 18px; }}
    }}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("The model file is missing. Keep delivery_time_random_forest.pkl beside app.py.")
    st.stop()

try:
    model = load_model()
except Exception as exc:
    st.error("The model could not be loaded. This project requires scikit-learn 1.6.1.")
    st.exception(exc)
    st.stop()

# ----------------------------- Shared UI -------------------------------------
def hero(kicker, title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{kicker}</div>'
        f'<h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )

def metric_card(kicker, value, note):
    st.markdown(
        f'<div class="card"><div class="card-kicker">{kicker}</div>'
        f'<div class="card-value">{value}</div><div class="card-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

# ----------------------------- Pages -----------------------------------------
if page == "Overview":
    hero("SMART FOOD DELIVERY • MACHINE LEARNING", "Every delivery, a little more predictable.", 
         "Estimate the remaining journey after pickup using delivery conditions and a trained Random Forest model.")
    st.markdown('<div class="section-title">Model snapshot</div><div class="section-sub">Performance measured on the held-out test set.</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Mean absolute error", "4.67 min", "Average absolute prediction error")
    with c2: metric_card("Root mean squared error", "5.76 min", "Penalises larger prediction errors")
    with c3: metric_card("R² score", "0.660", "Explains around 66% of test-set variance")
    st.write("")
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.markdown('<div class="card"><div class="card-kicker">HOW IT WORKS</div><h3>From pickup to prediction</h3><p class="muted">Provide a few details about the rider, route and delivery environment. The model processes these inputs and returns an estimated remaining delivery time.</p><ol><li>Enter rider and order details</li><li>Describe traffic, weather and route distance</li><li>Generate an estimate from the trained model</li></ol></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><div class="card-kicker">BEST PERFORMING MODEL</div><h2>🌳 Random Forest</h2><p class="muted">Selected after comparing three regression algorithms in the experiment.</p><div style="font-size:2rem;font-weight:900;color:#EA580C">4.67 min</div><p class="muted">MAE on the held-out test set</p></div>', unsafe_allow_html=True)
    st.info("Academic demonstration based on the Zomato dataset. The source data represents deliveries in India; results should not be treated as a validated estimate for other markets.")

elif page == "Estimate delivery":
    hero("PREDICTION WORKSPACE", "Estimate a delivery", "Tell us what the delivery looks like. We'll estimate the time remaining after pickup.")
    st.markdown('<div class="section-sub">Complete the details below, then generate your estimate.</div>', unsafe_allow_html=True)
    with st.form("delivery_inputs"):
        st.markdown("### 🧑‍✈️ Rider details")
        a, b, c = st.columns(3)
        with a:
            age = st.number_input("Rider age", min_value=18, max_value=60, value=28, step=1)
        with b:
            rating = st.number_input("Rider rating", min_value=1.0, max_value=5.0, value=4.6, step=0.1, format="%.1f")
        with c:
            vehicle_condition = st.selectbox("Vehicle condition", [0, 1, 2], index=2, help="Use the condition scale represented in the training data.")
        st.markdown("---")
        st.markdown("### 📍 Route & order")
        a, b, c = st.columns(3)
        with a:
            distance = st.number_input("Delivery distance (km)", min_value=0.1, max_value=100.0, value=8.5, step=0.1)
        with b:
            multiple_deliveries = st.selectbox("Other deliveries on this trip", [0, 1, 2, 3], index=0)
        with c:
            order_type = st.selectbox("Order type", ["Meal", "Buffet", "Drinks", "Snack"])
        st.markdown("---")
        st.markdown("### 🌦️ Delivery conditions")
        a, b, c = st.columns(3)
        with a:
            weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Fog", "Stormy", "Sandstorms", "Windy"])
        with b:
            traffic = st.selectbox("Road traffic", ["Low", "Medium", "High", "Jam"])
        with c:
            vehicle_type = st.selectbox("Vehicle type", ["motorcycle", "scooter", "electric_scooter", "bicycle"])
        a, b = st.columns(2)
        with a:
            festival = st.selectbox("Festival day?", ["No", "Yes"])
        with b:
            city = st.selectbox("City category", ["Metropolitian", "Urban", "Semi-Urban"])
        submitted = st.form_submit_button("🛵  Calculate delivery estimate", use_container_width=True, type="primary")

    if submitted:
        input_data = pd.DataFrame([{
            "Delivery_person_Age": float(age),
            "Delivery_person_Ratings": float(rating),
            "Distance_km": float(distance),
            "Vehicle_condition": int(vehicle_condition),
            "multiple_deliveries": float(multiple_deliveries),
            "Weather_conditions": weather,
            "Road_traffic_density": traffic,
            "Type_of_order": order_type,
            "Type_of_vehicle": vehicle_type,
            "Festival": festival,
            "City": city,
        }])
        try:
            prediction = max(0.0, float(model.predict(input_data)[0]))
            st.markdown(
                f'<div class="result"><div class="result-label">Estimated remaining delivery time</div>'
                f'<div class="result-number">{prediction:.1f} <span style="font-size:1.35rem">minutes</span></div>'
                f'<div class="result-copy">Estimated time from pickup to delivery • Not a guaranteed arrival time</div></div>',
                unsafe_allow_html=True,
            )
            st.caption("The model's test-set MAE was approximately 4.67 minutes. Individual predictions can differ by more.")
            with st.expander("Review the information sent to the model"):
                st.dataframe(input_data, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error("The model could not generate a prediction for these inputs.")
            st.exception(exc)

elif page == "Model performance":
    hero("EXPERIMENT RESULTS", "How the models performed", "A comparison of the three regression algorithms evaluated in this project.")
    results = pd.DataFrame({
        "Model": ["Linear Regression", "Decision Tree", "Random Forest"],
        "MAE (minutes)": [5.714, 6.216, 4.666],
        "RMSE (minutes)": [7.102, 7.788, 5.764],
        "R²": [0.484, 0.379, 0.660],
    })
    st.markdown("### Test-set comparison")
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.markdown("### Error comparison")
    st.bar_chart(results.set_index("Model")[["MAE (minutes)", "RMSE (minutes)"]])
    st.markdown("### R² comparison")
    st.bar_chart(results.set_index("Model")[["R²"]])
    st.success("Random Forest was the best-performing model in this experiment: it had the lowest MAE and RMSE and the highest R².")
    st.caption("Values are rounded for display. MAE and RMSE are in minutes; R² is unitless.")

elif page == "About project":
    hero("PROJECT PROFILE", "Built to estimate the final leg", "An academic machine-learning project exploring how delivery conditions relate to post-pickup delivery time.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="card"><div class="card-kicker">DATA & FEATURES</div><h3>Dataset and inputs</h3><p class="muted">The experiment uses the Zomato delivery dataset. Inputs include rider age and rating, delivery distance, vehicle condition, multiple deliveries, weather, traffic, order type, vehicle type, festival and city category.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><div class="card-kicker">ALGORITHMS</div><h3>Regression models</h3><ul><li>Linear Regression</li><li>Decision Tree Regressor</li><li>Random Forest Regressor</li></ul><p class="muted">Random Forest was selected based on the test-set evaluation.</p></div>', unsafe_allow_html=True)
    st.markdown("### Important research limitation")
    st.warning("The target was derived by subtracting the time between order placement and pickup from the dataset's Time_taken (min). Interpreting this as remaining time after pickup assumes Time_taken measures order-placement-to-delivery duration. Records without usable pickup/order times and records producing negative remaining time were excluded during target preparation.")
    st.markdown("### How to interpret an estimate")
    st.write("This tool is a classroom prototype, not a production dispatch system. The model was trained on an India-based dataset and has not been validated for Nigerian delivery operations or live traffic conditions.")
    st.caption("Model artifact: delivery_time_random_forest.pkl • Required scikit-learn version: 1.6.1")

st.markdown("---")
st.markdown('<div class="footnote">🛵 BiteRoute • Delivery Time Estimator &nbsp; | &nbsp; Academic prototype • Zomato dataset</div>', unsafe_allow_html=True)
