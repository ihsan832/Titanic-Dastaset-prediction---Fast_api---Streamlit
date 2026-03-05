import streamlit as st
import requests

st.set_page_config(page_title="Titanic Survival Prediction", layout="centered")

st.title("🚢 Titanic Survival Prediction App")
st.write("Frontend connected to FastAPI Backend")

st.divider()

# User Inputs
Pclass = st.selectbox("Passenger Class", [1, 2, 3])
Sex = st.selectbox("Sex", ["male", "female"])
Age = st.number_input("Age", 0.0, 100.0, 25.0)
SibSp = st.number_input("Siblings/Spouses", 0, 10, 0)
Parch = st.number_input("Parents/Children", 0, 10, 0)
Fare = st.number_input("Fare", 0.0, 500.0, 10.0)
Embarked = st.selectbox("Embarked", ["S", "C", "Q"])

if st.button("Predict"):

    url = "http://127.0.0.1:8000/predict"

    payload = {
        "Pclass": Pclass,
        "Sex": Sex,
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Embarked": Embarked
    }

    response = requests.post(url, json=payload)

    if response.status_code == 200:
        result = response.json()
        prediction = result.get("prediction")
        # accept either key name returned by backend
        probability = result.get("survival_probability", result.get("probability"))

        if prediction is None:
            st.error("API response missing 'prediction' field")
        else:
            if prediction == 1:
                st.success("✅ Survived")
            else:
                st.error("❌ Did Not Survive")

        if probability is None:
            st.warning("API response missing probability value")
        else:
            st.write(f"Survival Probability: {round(float(probability) * 100, 2)}%")
    else:
        st.error("Error connecting to API")