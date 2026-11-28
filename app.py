import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediksi Perkembangan Diabetes", page_icon="🩸", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")

LABEL = {
    "age": "Usia (tahun)",
    "sex": "Jenis kelamin",
    "bmi": "Indeks massa tubuh (BMI)",
    "bp": "Tekanan darah rata-rata (mmHg)",
    "s1": "Kolesterol total (tc)",
    "s2": "LDL (ldl)",
    "s3": "HDL (hdl)",
    "s4": "Rasio kolesterol total / HDL (tch)",
    "s5": "Log trigliserida (ltg)",
    "s6": "Glukosa darah (glu)",
}


# ----------------------------------------------------------------- Data
@st.cache_data
def load_data():
    X, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    return X, y


X, y = load_data()
FEATURES = list(X.columns)


# ----------------------------------------------------------------- Model
@st.cache_resource
def load_model():
    """Muat model.joblib. Jika gagal (mis. beda versi library), latih ulang otomatis."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        model = Pipeline([("scaler", StandardScaler()), ("clf", Ridge(alpha=1))])
        model.fit(X, y)
        return model


model = load_model()

# Hasil eksperimen (dari proses training): test set 20%, setelah tuning
HASIL = pd.DataFrame(
    {
        "MAE": [42.81, 43.41, 42.59],
        "RMSE": [53.78, 53.60, 52.39],
        "R2": [0.4541, 0.4577, 0.4819],
    },
    index=["Ridge Regression", "Random Forest", "Gradient Boosting"],
)
CV = pd.DataFrame(
    {
        "RMSE CV sebelum tuning": [55.37, 59.49, 61.20],
        "RMSE CV sesudah tuning": [55.37, 57.83, 58.30],
        "Parameter terbaik": [
            "alpha=1",
            "n_estimators=200, max_depth=None, min_samples_leaf=5",
            "n_estimators=100, learning_rate=0.05, max_depth=2",
        ],
    },
    index=["Ridge Regression", "Random Forest", "Gradient Boosting"],
)
MAE_MODEL = 42.81

# ----------------------------------------------------------------- UI
st.title("🩸 Prediksi Perkembangan Diabetes")
st.caption("Mini Project Machine Learning · Dataset: Diabetes (scikit-learn) · Model: Ridge Regression")
st.warning("Aplikasi ini hanya untuk pembelajaran dan **bukan** alat diagnosis medis.")

tab_pred, tab_model, tab_about = st.tabs(["🔮 Prediksi", "📊 Performa Model", "ℹ️ Tentang"])

with tab_pred:
    st.subheader("Masukkan data pasien")
    st.write("Nilai awal adalah rata-rata dataset. Hasil prediksi berupa skor perkembangan penyakit satu tahun kemudian.")

    values = {}
    cols = st.columns(3)
    for i, feat in enumerate(FEATURES):
        lo, hi, mean = float(X[feat].min()), float(X[feat].max()), float(X[feat].mean())
        with cols[i % 3]:
            if feat == "sex":
                pilihan = st.selectbox(LABEL[feat], ["Laki-laki", "Perempuan"], key=feat)
                values[feat] = 1.0 if pilihan == "Laki-laki" else 2.0
            elif feat == "age":
                values[feat] = float(st.slider(LABEL[feat], 18, 90, int(round(mean)), key=feat))
            else:
                pad = (hi - lo) * 0.1
                values[feat] = st.slider(
                    LABEL[feat], min_value=max(0.0, lo - pad), max_value=hi + pad, value=mean, key=feat
                )

    if st.button("Prediksi", type="primary", width="stretch"):
        X_new = pd.DataFrame([values])[FEATURES]
        pred = float(model.predict(X_new)[0])
        rata2 = float(y.mean())

        st.divider()
        st.success(f"### Skor perkembangan penyakit: {pred:.0f}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediksi", f"{pred:.0f}", f"{pred - rata2:+.0f} dari rata-rata dataset ({rata2:.0f})", delta_color="inverse")
        c2.metric("Perkiraan rentang", f"{max(pred - MAE_MODEL, 0):.0f} - {pred + MAE_MODEL:.0f}")
        kategori = "Rendah" if pred < 87 else ("Sedang" if pred <= 211 else "Tinggi")
        c3.metric("Kategori relatif", kategori)
        st.progress(float(np.clip((pred - y.min()) / (y.max() - y.min()), 0, 1)),
                    text=f"Posisi pada skala {y.min():.0f} - {y.max():.0f}")
        st.caption(
            f"Rentang dihitung dari rata-rata kesalahan model (MAE ≈ {MAE_MODEL:.0f}). "
            "Kategori memakai kuartil data: di bawah 87 rendah, di atas 211 tinggi. Semakin besar skor, semakin berat perkembangannya."
        )

with tab_model:
    st.subheader("Perbandingan Model (setelah tuning, pada test set)")
    st.dataframe(
        HASIL.style.format("{:.2f}", subset=["MAE", "RMSE"]).format("{:.4f}", subset=["R2"])
        .highlight_min(subset=["MAE", "RMSE"], axis=0, color="#cfe8cf")
        .highlight_max(subset=["R2"], axis=0, color="#cfe8cf"),
        width="stretch",
    )
    st.bar_chart(HASIL[["MAE", "RMSE"]])

    st.subheader("Dampak Hyperparameter Tuning (GridSearchCV, 5-fold, metrik RMSE)")
    st.dataframe(CV, width="stretch")
    st.caption(
        "Model dipilih berdasarkan RMSE cross-validation terendah (Ridge Regression). "
        "Nilai R² sekitar 0,45-0,48 untuk semua model: dataset ini memang sulit diprediksi dengan 10 fitur, "
        "sehingga model sederhana pun hampir sebaik model kompleks."
    )

    st.subheader("Pengaruh Fitur (|koefisien| pada data terstandarisasi)")
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        imp = pd.Series(np.abs(clf.coef_), index=[LABEL[f] for f in FEATURES]).sort_values()
        st.bar_chart(imp, horizontal=True)
    elif hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=[LABEL[f] for f in FEATURES]).sort_values()
        st.bar_chart(imp, horizontal=True)

with tab_about:
    st.markdown(
        """
**Dataset.** Diabetes (Efron et al., via scikit-learn): 442 pasien, 10 fitur dasar
(usia, jenis kelamin, BMI, tekanan darah, dan 6 hasil tes darah). Target adalah ukuran
kuantitatif perkembangan penyakit satu tahun setelah pengukuran awal (rentang 25-346).

**Metode.** `StandardScaler` dan model dibungkus dalam `Pipeline`. Tiga model regresi
dibandingkan (Ridge Regression, Random Forest, Gradient Boosting). Tuning memakai
`GridSearchCV` dengan `KFold` 5-fold dan metrik RMSE. Evaluasi akhir pada test set 20%
dengan MAE, RMSE, dan R².
"""
    )
