import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# 🔐 ---------------- LOGIN ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.markdown("## 🔐 Welcome to Mental Health Analyzer")
    st.write("Login to continue")

    user = st.text_input("Username")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user == "admin" and pwd == "1234":
            st.session_state.logged_in = True
            st.success("Login successful!")
            st.rerun()
        else:
            st.error("Invalid credentials")

    st.stop()

# 🎨 ---------------- STYLE ----------------
st.set_page_config(page_title="Mental Health Analyzer", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #e0c3fc, #8ec5fc);
}
h1, h2, h3 {
    color: #4F46E5;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🧠 Mental Health Analysis Dashboard")
st.markdown("### Predict and Analyze Mental Health Patterns")
st.warning("⚠️ Educational purpose only. Not a medical diagnosis.")

# ---------------- LOAD FILES ----------------
try:
    df = pd.read_csv("cleaned_df.csv")
    model = joblib.load("Random Forest_model.joblib")
    model_features = joblib.load("features.joblib")
except Exception as e:
    st.error(f"Error loading files: {e}")
    st.stop()

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("", ["📊 Dashboard", "🤖 Prediction"])

st.sidebar.markdown("---")
st.sidebar.metric("Total Records", len(df))
st.sidebar.info("""
**About Project**
- Predicts mental health risk
- Algorithm: Random Forest
- AI-based suggestions included
""")

# ===================== DASHBOARD ======================
if page == "📊 Dashboard":

    st.subheader("📊 Dataset Overview")
    st.dataframe(df.head(), use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Stress Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["Growing_Stress"], kde=True, ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("📉 Mood Swings Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["Mood_Swings"], kde=True, ax=ax)
        st.pyplot(fig)

    st.subheader("🔥 Top Influencing Factors")

    try:
        importances = model.feature_importances_
        feat_imp = pd.Series(importances, index=model_features).sort_values(ascending=False)
        st.bar_chart(feat_imp.head(10))
        st.info(f"📌 Most important factor: {feat_imp.idxmax()}")
    except:
        st.info("Model does not support feature importance")

# ===================== PREDICTION =====================
elif page == "🤖 Prediction":

    st.subheader("🤖 Predict Mental Health Risk")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 18, 100, 25)
        gender_ui = st.selectbox("Gender", ["Male", "Female"])
        family_history_ui = st.selectbox("Family History", ["No", "Yes"])

    with col2:
        stress = st.slider("Growing Stress", 0, 5, 2)
        mood = st.slider("Mood Swings", 0, 5, 2)
        work = st.slider("Work Interest", 0, 5, 3)

    gender = 1 if gender_ui == "Male" else 0
    family_history = 1 if family_history_ui == "Yes" else 0

    def prepare_input():
        input_dict = {col: 0 for col in model_features}

        if "Age" in model_features:
            input_dict["Age"] = age
        if "Growing_Stress" in model_features:
            input_dict["Growing_Stress"] = stress
        if "Mood_Swings" in model_features:
            input_dict["Mood_Swings"] = mood
        if "Work_Interest" in model_features:
            input_dict["Work_Interest"] = work

        if "Gender" in model_features:
            input_dict["Gender"] = gender
        else:
            col = f"Gender_{gender_ui}"
            if col in model_features:
                input_dict[col] = 1

        if "family_history" in model_features:
            input_dict["family_history"] = family_history
        else:
            col = f"family_history_{family_history_ui}"
            if col in model_features:
                input_dict[col] = 1

        return pd.DataFrame([input_dict])

    # 🤖 AI TIP FUNCTION
    def generate_tips(stress, mood, work, family_history):
        tips = []

        if stress > 3:
            tips.append("🧘 Try meditation or relaxation techniques")

        if mood > 3:
            tips.append("💬 Talk to someone you trust")

        if work < 2:
            tips.append("⚖️ Balance work with enjoyable activities")

        if family_history == 1:
            tips.append("🩺 Consider professional guidance")

        if not tips:
            tips.append("🌟 Maintain your healthy lifestyle!")

        return tips

    if st.button("🔍 Analyze Now"):

        input_df = prepare_input()

        with st.spinner("Analyzing..."):
            prediction = model.predict(input_df)[0]

            try:
                proba = model.predict_proba(input_df)[0][1]
            except:
                proba = None

        st.markdown("---")

        # 🎨 SMOOTH BACKGROUND CHANGE
        if prediction == 1:
            st.markdown("""
            <style>
            .stApp {
                background: linear-gradient(270deg, #ffb3ba, #ff758c);
                background-size: 400% 400%;
                animation: gradientMove 8s ease infinite;
            }
            @keyframes gradientMove {
                0% {background-position: 0% 50%;}
                50% {background-position: 100% 50%;}
                100% {background-position: 0% 50%;}
            }
            </style>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <style>
            .stApp {
                background: linear-gradient(270deg, #a8edea, #d4fc79);
                background-size: 400% 400%;
                animation: gradientMove 8s ease infinite;
            }
            @keyframes gradientMove {
                0% {background-position: 0% 50%;}
                50% {background-position: 100% 50%;}
                100% {background-position: 0% 50%;}
            }
            </style>
            """, unsafe_allow_html=True)

        # 🎭 Emotion-based Result
        if prediction == 1:
            st.error("🔴 High Risk")
            st.markdown("### 😢 You may be feeling overwhelmed or stressed")
        else:
            st.success("🟢 Low Risk")
            st.markdown("### 😊 You seem emotionally balanced and calm,keep up the good work")

        if proba is not None:
            st.metric("Risk Probability", f"{proba:.2f}")
            st.progress(float(proba))

        # 🤖 AI Suggestions
        st.subheader(" Personalized AI Suggestions")
        tips = generate_tips(stress, mood, work, family_history)

        for tip in tips:
            st.write(tip)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("✨ Built with Streamlit | Smart Mental Health Analyzer 🚀")