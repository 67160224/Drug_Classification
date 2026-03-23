# ==================================================
# 💊 app.py — Drug Recommendation System (Fixed)
# ==================================================

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier


# ==================================================
# ⚙️ 1) Page Config
# ==================================================
st.set_page_config(
    page_title="ระบบแนะนำยา",
    page_icon="💊",
    layout="centered"
)


# ==================================================
# 📦 2) Load + Train Model (แก้ตรงนี้)
# ==================================================
@st.cache_resource
def load_model():

    # โหลด dataset
    df = pd.read_csv("drug200.csv")
    df['Drug'] = df['Drug'].str.replace('drug', 'Drug')

    X = df.drop("Drug", axis=1)
    y = df["Drug"]

    categorical_features = ["Sex", "BP", "Cholesterol"]
    numeric_features = ["Age", "Na_to_K"]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(), categorical_features),
        ("num", "passthrough", numeric_features)
    ])

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    metadata = {
        "model_type": "RandomForestClassifier",
        "accuracy": pipeline.score(X_test, y_test)
    }

    return pipeline, metadata


with st.spinner("⏳ กำลังเตรียมโมเดล..."):
    pipeline, metadata = load_model()


# ==================================================
# 📊 3) Sidebar
# ==================================================
with st.sidebar:
    st.header("ℹ️ ข้อมูลโมเดล")
    st.write(f"**Model:** {metadata['model_type']}")
    st.write(f"**Accuracy:** {metadata['accuracy']*100:.2f}%")

    st.divider()

    st.warning("⚠️ ใช้เพื่อการแนะนำเบื้องต้นเท่านั้น")


# ==================================================
# 🏥 4) Header
# ==================================================
st.title("💊 ระบบแนะนำยาอัตโนมัติ")
st.write("กรอกข้อมูลผู้ป่วยเพื่อให้ AI วิเคราะห์")

st.divider()


# ==================================================
# 📋 5) Input
# ==================================================
st.subheader("📋 กรอกข้อมูลผู้ป่วย")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("อายุ", 1, 120, 30)
    sex = st.selectbox("เพศ", ["F", "M"])

with col2:
    bp = st.selectbox("ความดัน", ["LOW", "NORMAL", "HIGH"])
    cholesterol = st.selectbox("Cholesterol", ["NORMAL", "HIGH"])

na_to_k = st.number_input("Na_to_K", 0.0, 50.0, 15.0)

st.divider()


# ==================================================
# 🔘 6) Predict
# ==================================================
if st.button("🔍 แนะนำยา", use_container_width=True):

    input_data = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "BP": bp,
        "Cholesterol": cholesterol,
        "Na_to_K": na_to_k
    }])

    with st.spinner("🤖 กำลังวิเคราะห์..."):
        prediction = pipeline.predict(input_data)[0]
        probabilities = pipeline.predict_proba(input_data)[0]

    st.subheader("📊 ผลลัพธ์")
    st.success(f"💊 ยาที่แนะนำ: **{prediction}**")

    max_prob = float(max(probabilities))
    st.progress(max_prob, text=f"ความมั่นใจ: {max_prob*100:.2f}%")

    with st.expander("📋 ข้อมูลที่กรอก"):
        st.dataframe(input_data, use_container_width=True)


# ==================================================
# 🧾 7) Footer
# ==================================================
st.divider()
st.caption("© 2026 Drug Recommendation AI")