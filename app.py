import streamlit as st
import requests

BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Book Recommender", layout="wide")

st.title("📚 AI Book Recommendation System")


# ==========================
# Tabs
# ==========================

tab1, tab2, tab3, tab4 = st.tabs([
    "🔥 Popular",
    "🎯 Content Based",
    "👥 Collaborative",
    "🧠 Hybrid"
])


# ==========================
# POPULAR TAB
# ==========================

with tab1:

    st.header("Popular Books")

    if st.button("Show Popular Books"):

        res = requests.get(BASE + "/popular")

        if res.status_code == 200:

            books = res.json()["recommendations"]

            for b in books:
                st.write("📖", b)

        else:
            st.error("Backend error")


# ==========================
# CONTENT TAB
# ==========================

with tab2:

    st.header("Content Based Recommendation")

    genre = st.text_input("Enter genre (fantasy, romance, mystery, etc)")

    if st.button("Recommend Content"):

        res = requests.get(BASE + f"/content?genre={genre}")

        if res.status_code == 200:

            books = res.json()["recommendations"]

            for b in books:
                st.write("📖", b)

        else:
            st.error("Backend error")


# ==========================
# COLLABORATIVE TAB
# ==========================

with tab3:

    st.header("Collaborative Recommendation")

    user_id = st.number_input("Enter user ID", min_value=1, value=1)

    if st.button("Recommend Collaborative"):

        res = requests.get(BASE + f"/collaborative?user_id={user_id}")

        if res.status_code == 200:

            books = res.json()["recommendations"]

            for b in books:
                st.write("📖", b)

        else:
            st.error("Backend error")


# ==========================
# HYBRID TAB
# ==========================

with tab4:

    st.header("Hybrid Recommendation")

    user_id = st.number_input("Hybrid User ID", min_value=1, value=1)
    genre = st.text_input("Hybrid Genre")

    if st.button("Recommend Hybrid"):

        res = requests.get(
            BASE + f"/hybrid?user_id={user_id}&genre={genre}"
        )

        if res.status_code == 200:

            books = res.json()["recommendations"]

            for b in books:
                st.write("📖", b)

        else:
            st.error("Backend error")