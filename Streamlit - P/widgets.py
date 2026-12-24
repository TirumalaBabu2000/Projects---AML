import streamlit as st
import pandas as pd
import numpy as np

st.title("Text Input")

name = st.text_input("Enter your name")

age  = st.slider("Select your age", 0, 100, 25)

options = ["Python", "C", "Java", "C++"]
choice = st.selectbox("Select a programming language", options)
st.write(f"You selected: {choice}") 

if name :
    st.write(f"Hello {name}!")
st.write(f"You are {age} years old.")


data = {
    "Name": ["Alice", "Bob", "Charlie", "David"],
    "Age": [25, 30, 35, 40],
    "City": ["New York", "Los Angeles", "Chicago", "Houston"]
} 

df = pd.DataFrame(data)
df.to_csv("sample_data.csv", index=False)
st.write(df)

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
if uploaded_file is not None:
    uploaded_df = pd.read_csv(uploaded_file)
    st.write("Uploaded CSV file:")
    st.write(uploaded_df)
