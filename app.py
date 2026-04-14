import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import pickle
import numpy as np
import datetime

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load data
data = pd.read_csv("insurance.csv")

# ===== TITLE =====
st.markdown("<h1 style='text-align:center; color:#2E86C1;'>Medical Insurance Predictor</h1>", unsafe_allow_html=True)
st.markdown("---")

# ===== SIDEBAR INPUTS =====
st.sidebar.title("User Input")

age = st.sidebar.number_input("Age", 1, 100)
sex = st.sidebar.selectbox("Gender", ["male", "female"])
bmi = st.sidebar.number_input("BMI")
children = st.sidebar.number_input("Children", 0, 5)
smoker = st.sidebar.selectbox("Smoker", ["yes", "no"])
region = st.sidebar.selectbox("Region", ["southwest", "southeast", "northwest", "northeast"])

# Convert to numbers
sex_num = 0 if sex == "male" else 1
smoker_num = 1 if smoker == "yes" else 0

region_dict = {
    "southwest":0,
    "southeast":1,
    "northwest":2,
    "northeast":3
}
region_num = region_dict[region]

# ===== PREDICTION =====
if st.button("Predict"):
    input_data = np.array([[age, sex_num, bmi, children, smoker_num, region_num]])
    prediction = model.predict(input_data)

    st.markdown(f"""
    <div style="background-color:#D5F5E3;padding:15px;border-radius:10px;">
    <h3>Estimated Insurance Cost</h3>
    <h2 style="color:green;">₹ {prediction[0]:.2f}</h2>
    </div>
    """, unsafe_allow_html=True)

    # ===== SAVE HISTORY =====
    time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    new_data = pd.DataFrame([[age, sex, bmi, children, smoker, region, prediction[0], time]],
                            columns=["age","sex","bmi","children","smoker","region","prediction","time"])

    try:
        old = pd.read_csv("history.csv")
        new_data = pd.concat([old, new_data], ignore_index=True)
    except:
        pass

    new_data.to_csv("history.csv", index=False)

# ===== GRAPHS =====
st.subheader("Data Visualization")

plt.figure()
plt.scatter(data['age'], data['charges'])
plt.xlabel("Age")
plt.ylabel("Charges")
plt.title("Age vs Insurance Cost")
st.pyplot(plt)

plt.figure()
plt.scatter(data['bmi'], data['charges'])
plt.xlabel("BMI")
plt.ylabel("Charges")
plt.title("BMI vs Insurance Cost")
st.pyplot(plt)

# ===== PIE CHART =====
st.subheader("Smoker Analysis")

smoker_count = data['smoker'].value_counts()

plt.figure()
plt.pie(smoker_count, labels=["Non-Smoker", "Smoker"], autopct="%1.1f%%")
plt.title("Smoker Ratio")
st.pyplot(plt)

# ===== HISTORY TABLE =====
st.subheader("Prediction History")

try:
    hist = pd.read_csv("history.csv")
    st.dataframe(hist)
except:
    st.info("No history yet")