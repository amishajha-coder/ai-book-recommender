# Book Recommendation System

A full-stack book recommendation platform designed to help users discover books through multiple recommendation approaches, including popularity-based, content-based, collaborative, and hybrid filtering.


# Overview

This project provides personalized and genre-specific book recommendations using machine learning and data analysis techniques.

Features:
- Popular Books
- Genre-Based Recommendations
- User-Based Collaborative Recommendations
- Hybrid Recommendations



# Tech Stack

# Frontend:
- Streamlit

# Backend:
- FastAPI

# Libraries:
- Pandas
- NumPy
- Scikit-learn
- Surprise



# Dataset Used

- Books dataset
- User ratings dataset
- Tags dataset
- Book tags dataset



# Recommendation Methods

# Popularity-Based
Recommends books based on overall ratings and popularity.

# Content-Based Filtering
Suggests books based on:
- Title
- Author
- Genre
- Tags

# Collaborative Filtering
Recommends books based on similar users and rating behavior.

# Hybrid Filtering
Combines content-based and collaborative filtering for improved results.

---

# Project Structure

``` id="wpr7e4"
book-recommender/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
│
└── data/
    ├── books.csv
    ├── ratings.csv
    ├── tags.csv
    └── book_tags.csv
