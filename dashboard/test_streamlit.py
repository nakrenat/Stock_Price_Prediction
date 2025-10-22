import streamlit as st

st.title("🧪 Streamlit Test Sayfası")
st.write("Bu sayfa Streamlit'in düzgün çalışıp çalışmadığını test eder.")

if st.button("Test Et"):
    st.success("✅ Streamlit çalışıyor!")
    st.balloons()

st.sidebar.success("Sidebar da çalışıyor!") 