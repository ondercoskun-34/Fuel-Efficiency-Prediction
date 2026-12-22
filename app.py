import streamlit as st  # Web arayüzü
import pandas as pd  # Veri işlemleri
import pickle  # Scaler yükleme
from tensorflow.keras.models import load_model  # Model yükleme

st.set_page_config(
    page_title="Fuel Efficiency Prediction",
    page_icon="🏎️",
    layout="centered"
)

model = load_model('ann_model.keras', compile=False)  # ANN modelini yükle
sc = pickle.load(open('scaler.pkl', 'rb'))  # Scaler nesnesini yükle

# Arayüz tasarımı
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071526, #123650, #07575B);
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1000px;
    padding-top: 3rem;
}

h1, h2, h3, p, label {
    color: #F1F5F9 !important;
}

.hero {
    background: linear-gradient(120deg, #007CF0, #00BFA6);
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 30px #00000040;
}

.hero h1 {
    font-size: 42px;
    margin: 0;
}

.stButton > button {
    background: linear-gradient(90deg, #FF9800, #FF5722);
    color: white;
    font-size: 19px;
    font-weight: bold;
    border: none;
    border-radius: 12px;
    height: 55px;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #FF5722, #FF9800);
    color: white;
    box-shadow: 0 0 20px #FF980080;
}

[data-testid="stMetric"] {
    background: #FFFFFF12;
    border: 1px solid #00D9B5;
    padding: 20px;
    border-radius: 15px;
}

[data-testid="stMetricValue"] {
    color: #39FFB6 !important;
    font-weight: bold;
}

[data-testid="stMetricLabel"] {
    color: white !important;
}

.result {
    background: linear-gradient(120deg, #00796B, #00BFA5);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #A7D8E8;
    padding: 20px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# Ana başlık
st.markdown("""
<div class="hero">
    <h1>🏎️ Fuel Efficiency Prediction</h1>
    <p>Artificial Neural Network | Intelligent Vehicle Analytics</p>
</div>
""", unsafe_allow_html=True)

# Model performansı
m1, m2, m3 = st.columns(3)

m1.metric("R² Score", "0.9152")
m2.metric("RMSE", "2.1350")
m3.metric("MAE", "1.6513")

st.divider()

st.subheader("⚙️ Vehicle Specifications")
st.write("Enter the vehicle specifications to estimate fuel efficiency.")

col1, col2 = st.columns(2)  # İki sütun oluştur

with col1:
    acceleration = st.number_input("Acceleration (seconds)", 8.0, 25.0, 15.0)
    cylinders = st.selectbox("Cylinders", [3, 4, 5, 6, 8], index=1)
    weight = st.number_input("Weight (lbs)", 1500, 5200, 3000)
    displacement = st.number_input("Displacement (cu. in.)", 60, 460, 150)

with col2:
    horsepower = st.number_input("Horsepower (hp)", 40, 250, 100)
    model_year = st.selectbox("Model Year", list(range(1970, 1983)), index=10)
    origin = st.selectbox("Origin", ["USA", "Europe", "Japan"])

st.write("")

if st.button("⚡ Predict Fuel Efficiency", use_container_width=True):

    data = pd.DataFrame({
        'acceleration': [acceleration],
        'cylinders': [cylinders],
        'weight': [weight],
        'displacement': [displacement],
        'horsepower': [horsepower],
        'model_year': [model_year - 1900],
        'origin_2': [int(origin == "Europe")],
        'origin_3': [int(origin == "Japan")]
    })  # Kullanıcı verilerini oluştur

    data = data[sc.feature_names_in_]  # Sütun sırasını koru
    data = sc.transform(data)  # Verileri standartlaştır
    prediction = model.predict(data, verbose=0)[0][0]  # MPG tahmini

    if prediction > 0:

        consumption = 235.2146 / prediction  # L/100 km dönüşümü

        st.markdown(f"""
        <div class="result">
            <p>ESTIMATED FUEL EFFICIENCY</p>
            <h1 style="font-size:60px;">{prediction:.2f} MPG</h1>
            <h3>{consumption:.2f} L/100 km</h3>
            <p>✓ Prediction completed successfully</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.warning("Invalid prediction. Please check the vehicle specifications.")

st.divider()

st.caption("Model trained on historical vehicle data from 1970–1982.")

st.markdown("""
<div class="footer">
    Developed by <b>Önder Coşkun</b> | Data Scientist
    <br>
    Machine Learning & Artificial Intelligence
</div>
""", unsafe_allow_html=True)