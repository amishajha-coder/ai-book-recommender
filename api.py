from fastapi import FastAPI
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

print("Loading datasets...")

# =========================
# LOAD DATA
# =========================

books = pd.read_csv("data/books.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")
book_tags = pd.read_csv("data/book_tags.csv")

print("Datasets loaded.")


# =========================
# CREATE GENRES COLUMN
# =========================

print("Creating genres...")

book_tags = book_tags.merge(tags, on="tag_id")

book_tags = book_tags.merge(
    books[['book_id', 'best_book_id']],
    left_on="goodreads_book_id",
    right_on="best_book_id"
)

genres = (
    book_tags.groupby("book_id")["tag_name"]
    .apply(lambda x: " ".join(map(str, x)))
    .reset_index()
)

books = books.merge(genres, on="book_id", how="left")

books.rename(columns={"tag_name": "genres"}, inplace=True)

books["genres"] = books["genres"].fillna("").astype(str)

print("Genres ready.")


# =========================
# POPULAR BOOKS MODEL
# =========================

popular_books = books.sort_values(
    "ratings_count",
    ascending=False
).head(50)


# =========================
# COLLABORATIVE MODEL
# =========================

print("Building collaborative model...")

active_users = ratings['user_id'].value_counts()
active_users = active_users[active_users >= 50].index

filtered_ratings = ratings[
    ratings['user_id'].isin(active_users)
]

user_book_matrix = filtered_ratings.pivot_table(
    index="user_id",
    columns="book_id",
    values="rating"
).fillna(0)

user_similarity = cosine_similarity(user_book_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_book_matrix.index,
    columns=user_book_matrix.index
)

print("Collaborative model ready.")


# =========================
# GET ALL GENRES
# =========================

@app.get("/genres")
def get_genres():

    g = set()

    for row in books["genres"]:
        for word in str(row).split():
            if len(word) > 3:
                g.add(word.lower())

    return sorted(list(g))


# =========================
# POPULAR ENDPOINT
# =========================

@app.get("/popular")
def popular():

    return {
        "recommendations":
        popular_books["title"].tolist()
    }


# =========================
# CONTENT BASED
# =========================

@app.get("/content")
def content(genre: str):

    genre = genre.lower()

    filtered = books[
        books["genres"]
        .str.lower()
        .str.contains(genre, na=False)
    ]

    if len(filtered) == 0:

        return {
            "recommendations":
            popular_books["title"].tolist()
        }

    recs = filtered.sort_values(
        "average_rating",
        ascending=False
    ).head(20)

    return {
        "recommendations":
        recs["title"].tolist()
    }


# =========================
# COLLABORATIVE
# =========================

@app.get("/collaborative")
def collaborative(user_id: int):

    if user_id not in user_similarity_df.index:

        return {
            "recommendations":
            popular_books["title"].tolist()
        }

    similar_users = (
        user_similarity_df[user_id]
        .sort_values(ascending=False)
        .index[1:6]
    )

    recommended_books = (
        filtered_ratings[
            filtered_ratings["user_id"].isin(similar_users)
        ]
        ["book_id"]
        .value_counts()
        .head(20)
        .index
    )

    recs = books[
        books["book_id"].isin(recommended_books)
    ]

    return {
        "recommendations":
        recs["title"].tolist()
    }


# =========================
# HYBRID
# =========================

@app.get("/hybrid")
def hybrid(user_id: int, genre: str):

    genre = genre.lower()

    content_books = books[
        books["genres"]
        .str.lower()
        .str.contains(genre, na=False)
    ]["book_id"].tolist()

    if user_id not in user_similarity_df.index:

        recs = books[
            books["book_id"].isin(content_books)
        ].head(20)

        return {
            "recommendations":
            recs["title"].tolist()
        }

    similar_users = (
        user_similarity_df[user_id]
        .sort_values(ascending=False)
        .index[1:6]
    )

    collaborative_books = (
        filtered_ratings[
            filtered_ratings["user_id"].isin(similar_users)
        ]
        ["book_id"]
        .value_counts()
        .index
    )

    hybrid_books = list(set(content_books) & set(collaborative_books))

    if len(hybrid_books) == 0:

        hybrid_books = content_books

    recs = books[
        books["book_id"].isin(hybrid_books)
    ].head(20)

    return {
        "recommendations":
        recs["title"].tolist()
    }


print("API READY.")
