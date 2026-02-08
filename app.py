import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pandas as pd

st.title("Iris Flower Species Prediction🌸")

# Load Dataset
df = pd.read_csv("Iris.csv")
X = df.drop(columns=['Species','Id'])
y = df['Species']

# Encoder and Scaler
le = LabelEncoder()
le.fit(y)

scaler = StandardScaler()
scaler.fit(X)

# Load Model
model = load_model("iris_ann_model.keras")

# Input Section
st.subheader("Enter Flower Measurements")

sepal_length = st.number_input("Sepal Length (cm)", value=5.1)
sepal_width = st.number_input("Sepal Width (cm)", value=3.5)
petal_length = st.number_input("Petal Length (cm)", value=1.4)
petal_width = st.number_input("Petal Width (cm)", value=0.2)

# Prediction
if st.button("Predict"):

    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    pred_class = np.argmax(prediction)
    species = le.inverse_transform([pred_class])[0]

    st.success(f"Predicted Species: {species}")

    # Show ONLY predicted image
    if species == "Iris-setosa":
        st.image("images/setosa.jpg", caption="Iris Setosa", width=350)

    elif species == "Iris-versicolor":
        st.image("images/versicolor.jpg", caption="Iris Versicolor", width=350)

    elif species == "Iris-virginica":
        st.image("images/virginica.jpg", caption="Iris Virginica", width=350)
