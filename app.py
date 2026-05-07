import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# load saved files
model = pickle.load(open("model.pkl", "rb"))
pca = pickle.load(open("pca.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("SmartCart Customer Segmentation")

st.write("Enter customer information")

income = st.number_input("Income", min_value=0)
spending = st.number_input("Total Spending", min_value=0)

if st.button("Predict Cluster"):

    # create input
    data = np.array([[income, spending]])

    # scale
    scaled_data = scaler.transform(data)

    # PCA transform
    pca_data = pca.transform(scaled_data)

    # predict
    prediction = model.predict(pca_data)

    st.success(f"Customer belongs to Cluster {prediction[0]}")