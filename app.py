import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="AIML Prediction System",
    page_icon="🚀",
    layout="centered"
)

st.title("🚀 AIML Prediction System")
st.write("### Session 23 Assignment")

algorithm = st.sidebar.selectbox(
    "Choose Algorithm",
    (
        "Linear Regression",
        "Logistic Regression",
        "KNN",
        "Naive Bayes"
    )
)

if algorithm == "Linear Regression":
    st.header("📈 Linear Regression Prediction")

    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")

    crim = st.number_input("CRIM", min_value=0.0, value=0.10)
    zn = st.number_input("ZN", min_value=0.0, value=18.0)
    indus = st.number_input("INDUS", min_value=0.0, value=2.31)
    chas = st.number_input("CHAS", min_value=0, max_value=1, value=0)
    nox = st.number_input("NOX", min_value=0.0, value=0.54)
    rm = st.number_input("RM", min_value=0.0, value=6.50)
    age = st.number_input("AGE", min_value=0.0, value=65.0)
    dis = st.number_input("DIS", min_value=0.0, value=4.09)
    rad = st.number_input("RAD", min_value=1, value=4)
    tax = st.number_input("TAX", min_value=0, value=296)
    ptratio = st.number_input("PTRATIO", min_value=0.0, value=15.3)
    b = st.number_input("B", min_value=0.0, value=396.90)
    lstat = st.number_input("LSTAT", min_value=0.0, value=4.98)

    input_data = pd.DataFrame([[
        crim, zn, indus, chas, nox, rm,
        age, dis, rad, tax, ptratio, b, lstat
    ]], columns=[
        "crim", "zn", "indus", "chas", "nox", "rm",
        "age", "dis", "rad", "tax", "ptratio", "b", "lstat"
    ])

    scaled_data = scaler.transform(input_data)

    if st.button("Predict"):
     prediction = model.predict(scaled_data)
     st.success(f"🏠 Predicted House Price: {prediction[0]:.2f}")


elif algorithm == "Logistic Regression":

    st.header("📧 Spam Email Detection")
    st.write("Enter an email message below to check whether it is Spam or Not Spam.")

    model = joblib.load("logistic_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")    

    message = st.text_area(
    "Enter Email Message",
    placeholder="Type or paste the email message here..."
)
    if st.button("Predict Email"):

     if message.strip() == "":
        st.warning("Please enter an email message.")
     else:
        message_vector = vectorizer.transform([message])
        prediction = model.predict(message_vector)

        if prediction[0] == 1:
            st.error("🚫 Spam Email")
        else:
            st.success("✅ Not Spam") 

elif algorithm == "KNN":

    st.header("🩺 Diabetes Prediction (KNN)")

    model = joblib.load("knn_model.pkl")
    scaler = joblib.load("knn_scaler.pkl")



    pregnancies = st.number_input("Pregnancies", min_value=0, value=2)
    glucose = st.number_input("Glucose", min_value=0, value=120)
    bloodpressure = st.number_input("Blood Pressure", min_value=0, value=70)
    skinthickness = st.number_input("Skin Thickness", min_value=0, value=20)
    insulin = st.number_input("Insulin", min_value=0, value=80)
    bmi = st.number_input("BMI", min_value=0.0, value=28.5)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5)
    age = st.number_input("Age", min_value=1, value=30)

    input_data = pd.DataFrame([[
    pregnancies,glucose,bloodpressure,
    skinthickness,insulin,bmi,
    dpf,age]], columns=[
    "Pregnancies","Glucose","BloodPressure",
    "SkinThickness","Insulin","BMI",
    "DiabetespedigreeFunction","Age"
   ])

    scaled_data = scaler.transform(input_data)

    if st.button("Predict Diabetes"):

     prediction = model.predict(scaled_data)

     if prediction[0] == 1:
        st.error("🔴 Diabetic")
     else:
        st.success("🟢 Non-Diabetic")


elif algorithm == "Naive Bayes":

    st.header("🩺 Diabetes Prediction (Naive Bayes)")

    model = joblib.load("naive_bayes_model.pkl")
    scaler = joblib.load("naive_bayes_scaler.pkl")

    pregnancies = st.number_input("Pregnancies", min_value=0, value=2)
    glucose = st.number_input("Glucose", min_value=0, value=120)
    bloodpressure = st.number_input("Blood Pressure", min_value=0, value=70)
    skinthickness = st.number_input("Skin Thickness", min_value=0, value=20)
    insulin = st.number_input("Insulin", min_value=0, value=80)
    bmi = st.number_input("BMI", min_value=0.0, value=28.5)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5)
    age = st.number_input("Age", min_value=1, value=30)


    input_data = pd.DataFrame([[
    pregnancies, glucose,bloodpressure,
    skinthickness,insulin,bmi,
    dpf,age]], columns=[
    "Pregnancies","Glucose","BloodPressure",
    "SkinThickness","Insulin","BMI",
    "DiabetespedigreeFunction","Age"
    ])


    scaled_data = scaler.transform(input_data)

    if st.button("Predict Diabetes (Naive Bayes)"):

     prediction = model.predict(scaled_data)

     if prediction[0] == 1:
        st.error("🔴 Diabetic")
     else:
        st.success("🟢 Non-Diabetic")