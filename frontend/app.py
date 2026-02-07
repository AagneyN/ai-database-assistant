import streamlit as st
import requests

st.title("AI Database Assistant 🤖")

query = st.text_input("Ask your database-related question")

if st.button("Ask"):
    res = requests.post("http://localhost:8000/chat", params={"query": query})
    st.markdown("### Answer")
    st.write(res.json()["response"])