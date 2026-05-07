import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent / "adaboost_rumah.pkcls"

# Fitur sesuai domain Orange model (urutan HARUS sama seperti saat training)
# Model ini menggunakan dataset Real Estate Taiwan
FEATURE_CONFIG = {
    "X1 transaction date": {
        "type": "numeric",
        "input": "slider",
        "min": 2012.0,
        "max": 2014.0,
        "default": 2013.0,
        "step": 0.083,  # ~1 bulan
        "label": "X1 – Tanggal Transaksi (tahun desimal)",
        "help": "Contoh: 2013.5 = pertengahan 2013"
    },
    "X2 house age": {
        "type": "numeric",
        "input": "slider",
        "min": 0.0,
        "max": 50.0,
        "default": 10.0,
        "step": 0.5,
        "label": "X2 – Usia Bangunan (tahun)",
        "help": "Usia bangunan dalam tahun"
    },
    "X3 distance to the nearest MRT station": {
        "type": "numeric",
        "input": "number",
        "min": 0.0,
        "max": 7000.0,
        "default": 500.0,
        "step": 10.0,
        "label": "X3 – Jarak ke Stasiun MRT Terdekat (meter)",
        "help": "Jarak dalam meter ke stasiun MRT terdekat"
    },
    "X4 number of convenience stores": {
        "type": "numeric",
        "input": "slider",
        "min": 0,
        "max": 10,
        "default": 5,
        "step": 1,
        "label": "X4 – Jumlah Minimarket di Sekitar",
        "help": "Jumlah convenience store dalam radius tertentu"
    },
    "X5 latitude": {
        "type": "numeric",
        "input": "number",
        "min": 24.93,
        "max": 25.02,
        "default": 24.97,
        "step": 0.001,
        "label": "X5 – Latitude",
        "help": "Koordinat latitude lokasi properti"
    },
    "X6 longitude": {
        "type": "numeric",
        "input": "number",
        "min": 121.47,
        "max": 121.57,
        "default": 121.53,
        "step": 0.001,
        "label": "X6 – Longitude",
        "help": "Koordinat longitude lokasi properti"
    },
}

# ─────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #555;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .result-box {
        background: linear-gradient(135deg, #0f3460, #16213e);
        border-radius: 16px;
        padding: 2rem;
        color: white;
        text-align: center;
    }
    .result-label {
        font-size: 0.9rem;
        opacity: 0.75;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }
    .result-value {
        font-size: 3rem;
        font-weight: 700;
        color: #e94560;
    }
    .result-unit {
        font-size: 1rem;
        opacity: 0.8;
        margin-top: 0.25rem;
    }
    .info-card {
        background: #f8f9ff;
        border-left: 4px solid #e94560;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        font-size: 0.9rem;
        color: #333;
    }
    [data-testid="stSidebar"] {
        background-color: #f0f2f6;
    }
    .stButton > button {
        background: linear-gradient(135deg, #e94560, #0f3460);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-size: 1.05rem;
        font-weight: 600;
        width: 100%;
        cursor: pointer;
        transition: opacity 0.2s;
    }
    .stButton > button:hover {
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}\n"
            "Pastikan file 'adaboost_rumah.pkcls' ada di repository GitHub yang sama."
        )
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


# ─────────────────────────────────────────────
# PREDICTION FUNCTIONS
# ─────────────────────────────────────────────
def predict_sklearn_style(model, input_df):
    """Coba prediksi dengan API sklearn-like."""
    skl = getattr(model, "skl_model", None)
    if skl is not None and hasattr(skl, "predict"):
        return float(skl.predict(input_df.values)[0])
    if hasattr(model, "predict"):
        return float(model.predict(input_df.values)[0])
    raise AttributeError("Model tidak memiliki method predict sklearn-like.")


def predict_orange_style(model, input_df):
    """Fallback: konversi ke Orange Table lalu prediksi."""
    import Orange.data as od

    attrs = []
    row = []
    for col in input_df.columns:
        val = input_df[col].iloc[0]
        attrs.append(od.ContinuousVariable(col))
        row.append(float(val))

    domain = od.Domain(attrs)
    table = od.Table.from_numpy(domain, np.array([row]))
    result = model(table)
    return float(result[0])


def run_prediction(model, input_df):
    """Jalankan prediksi dengan fallback otomatis."""
    try:
        return predict_sklearn_style(model, input_df), "sklearn"
    except Exception as e1:
        try:
            return predict_orange_style(model, input_df), "orange"
        except Exception as e2:
            raise RuntimeError(
                f"Prediksi gagal.\nSklearn error: {e1}\nOrange error: {e2}"
            )


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/home.png", width=64)
    st.title("Cara Penggunaan")
    st.markdown("""
1. **Isi semua input** fitur properti di panel utama
2. Klik tombol **🔮 Prediksi Harga**
3. Hasil prediksi harga akan ditampilkan

---
**📦 Model:**  
AdaBoost Regressor dari Orange Data Mining  
File: `adaboost_rumah.pkcls`  
Disimpan di GitHub repository yang sama.

---
**📊 Dataset:**  
Real Estate Valuation – Taiwan  
Target: Harga per unit area  
(10.000 TWD / ping)
    """)
    st.markdown("---")
    st.caption("Dibuat dengan Streamlit + Orange3")


# ─────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">🏠 Prediksi Harga Rumah</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Aplikasi ini menggunakan model AdaBoost hasil training dari '
    'Orange Data Mining untuk memprediksi harga properti per unit area.</p>',
    unsafe_allow_html=True
)

# Load model
try:
    model = load_model()
    st.success(f"✅ Model berhasil dimuat: `{MODEL_PATH.name}`")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:
    st.error(f"❌ Gagal memuat model: {e}")
    st.stop()

st.divider()

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
col_left, col_right = st.columns([1.2, 1], gap="large")

with col_left:
    st.subheader("📋 Input Data Properti")

    with st.form("prediction_form"):
        input_data = {}

        for feat_name, config in FEATURE_CONFIG.items():
            label = config.get("label", feat_name)
            help_text = config.get("help", "")

            if config["input"] == "slider":
                val = st.slider(
                    label,
                    min_value=float(config["min"]),
                    max_value=float(config["max"]),
                    value=float(config["default"]),
                    step=float(config.get("step", 0.5)),
                    help=help_text
                )
            elif config["input"] == "number":
                val = st.number_input(
                    label,
                    min_value=float(config["min"]),
                    max_value=float(config["max"]),
                    value=float(config["default"]),
                    step=float(config.get("step", 1.0)),
                    help=help_text
                )
            elif config["type"] == "categorical":
                val = st.selectbox(label, options=config["options"], help=help_text)
            else:
                val = st.text_input(label, value=str(config["default"]), help=help_text)

            input_data[feat_name] = val

        submitted = st.form_submit_button("🔮 Prediksi Harga", use_container_width=True)

# ─────────────────────────────────────────────
# RESULT
# ─────────────────────────────────────────────
with col_right:
    st.subheader("📊 Hasil Prediksi")

    if submitted:
        input_df = pd.DataFrame([input_data])
        # Pastikan urutan kolom sesuai FEATURE_CONFIG
        input_df = input_df[list(FEATURE_CONFIG.keys())]

        # Konversi ke numerik
        for col in input_df.columns:
            try:
                input_df[col] = pd.to_numeric(input_df[col])
            except Exception:
                pass

        try:
            prediction, method = run_prediction(model, input_df)

            # Tampilkan hasil
            st.markdown(f"""
<div class="result-box">
    <p class="result-label">Prediksi Harga per Unit Area</p>
    <p class="result-value">{prediction:.2f}</p>
    <p class="result-unit">× 10.000 TWD per ping (~3,3 m²)</p>
</div>
""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="info-card">
  💡 Setara dengan sekitar <strong>{prediction * 10000:,.0f} TWD</strong> per ping<br>
  🔧 Prediksi menggunakan metode: <code>{method}</code>
</div>
""", unsafe_allow_html=True)

            # Tabel input
            st.markdown("**Data yang diinputkan:**")
            display_df = input_df.T.rename(columns={0: "Nilai"})
            display_df.index = [FEATURE_CONFIG[k].get("label", k) for k in FEATURE_CONFIG.keys()]
            st.dataframe(display_df, use_container_width=True)

        except RuntimeError as e:
            st.error(f"❌ Prediksi gagal:\n\n{e}")
        except Exception as e:
            st.error(f"❌ Error tidak terduga: {e}")

    else:
        st.markdown("""
<div class="info-card">
👈 Isi data properti di sebelah kiri, lalu klik <strong>Prediksi Harga</strong> untuk melihat hasil.
</div>
""", unsafe_allow_html=True)

        st.markdown("**Tentang Model:**")
        st.markdown("""
| Parameter | Nilai |
|-----------|-------|
| Algoritma | AdaBoost Regressor |
| Base Estimator | Decision Tree |
| Dataset | Real Estate Taiwan |
| Target | Harga/unit area (10K TWD/ping) |
| Fitur | 6 variabel input |
""")
