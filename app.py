import streamlit as st
import pandas as pd
from sklearn.linear_model import Lasso
import matplotlib.pyplot as plt


st.set_page_config(page_title="Stress Predictor", layout="wide")
st.title("Stress Predictor using Lasso Regression")
st.markdown("Predict your stress score based on lifestyle factors and see key contributors.")


data = pd.read_csv("dataset.csv")

X = data.drop("Stress", axis=1)
y = data["Stress"]


lasso = Lasso(alpha=0.1)
lasso.fit(X, y)


st.sidebar.header("Enter Your Lifestyle Data")
sleep = st.sidebar.slider("Sleep (hours/day)", 0, 12, 7)
diet = st.sidebar.slider("Diet Quality (1-5)", 1, 5, 3)
workload = st.sidebar.slider("Workload (hours/day)", 0, 16, 8)
family = st.sidebar.slider("Family Support (1-5)", 1, 5, 3)
social = st.sidebar.slider("Social Media Usage (hours/day)", 0, 12, 2)
financial = st.sidebar.slider("Financial Stress (1-5)", 1, 5, 3)
exercise = st.sidebar.slider("Exercise (hours/day)", 0, 5, 1)


if st.sidebar.button("Predict Stress"):
    # Collect input into DataFrame
    input_df = pd.DataFrame({
        "Sleep": [sleep],
        "Diet": [diet],
        "Workload": [workload],
        "FamilySupport": [family],
        "SocialMedia": [social],
        "FinancialStress": [financial],
        "Exercise": [exercise]
    })

 
    stress_pred = lasso.predict(input_df)[0]
    st.subheader("Predicted Stress Score:")
    
    # Stress gauge color
    if stress_pred < 4:
        color = "green"
    elif stress_pred < 7:
        color = "orange"
    else:
        color = "red"
    
    st.markdown(f"<h2 style='color:{color};'>{round(stress_pred,2)} / 10</h2>", unsafe_allow_html=True)


    st.subheader("Feature Importance (Lasso Coefficients)")
    importance = pd.DataFrame({
        "Feature": X.columns,
        "Coefficient": lasso.coef_
    }).sort_values(by="Coefficient", key=abs, ascending=False)
    st.dataframe(importance, use_container_width=True)


    st.subheader("Feature Importance Visualization")
    fig, ax = plt.subplots(figsize=(8,4))
    ax.barh(importance["Feature"], importance["Coefficient"], color="skyblue")
    ax.set_xlabel("Coefficient Value")
    ax.set_ylabel("Feature")
    ax.invert_yaxis()
    st.pyplot(fig)
