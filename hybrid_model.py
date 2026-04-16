import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ============================================
# LOAD DATA
# ============================================

print("Loading datasets...")

books = pd.read_csv("data/books.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")
book_tags = pd.read_csv("data/book_tags.csv")

print("Datasets loaded.\n")


# ============================================
# CREATE GENRES COLUMN USING TAGS
# ============================================

print("Creating genres from tags...")

book_tags = book_tags.merge(tags, on="tag_id")

book_tags = book_tags.merge(
    books[['book_id', 'best_book_id']],
    left_on="goodreads_book_id",
    right_on="best_book_id"
)

genres = book_tags.groupby("book_id")["tag_name"] \
    .apply(lambda x: " ".join(x)) \
    .reset_index()

books = books.merge(genres, on="book_id", how="left")

books.rename(columns={"tag_name": "genres"}, inplace=True)

books["genres"] = books["genres"].fillna("")

print("Genres created successfully.\n")


# ============================================
# CONTENT BASED RECOMMENDER
# ============================================

def recommend_by_genre(genre, n=10):

    filtered = books[
        books["genres"].str.contains(genre, case=False, na=False)
    ]

    if filtered.empty:
        return pd.DataFrame()

    return filtered[["book_id", "title", "authors"]].head(n)


def recommend_by_book(book, n=10):

    filtered = books[
        books["title"].str.contains(book, case=False, na=False)
    ]

    if filtered.empty:
        return pd.DataFrame()

    genre = filtered.iloc[0]["genres"]

    return recommend_by_genre(genre, n)


# ============================================
# COLLABORATIVE FILTERING MODEL
# ============================================

print("Building collaborative filtering model...")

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

print("Collaborative model ready.\n")


def recommend_by_user(user_id, n=10):

    if user_id not in user_book_matrix.index:
        return pd.DataFrame()

    user_vector = user_book_matrix.loc[user_id]

    similarity = cosine_similarity(
        [user_vector],
        user_book_matrix
    )[0]

    similarity_series = pd.Series(
        similarity,
        index=user_book_matrix.index
    )

    similar_users = similarity_series.sort_values(
        ascending=False
    )[1:6]

    similar_user_ids = similar_users.index

    recommended_books = filtered_ratings[
        filtered_ratings["user_id"].isin(similar_user_ids)
    ]["book_id"].value_counts().head(n).index

    return books[
        books["book_id"].isin(recommended_books)
    ][["book_id", "title", "authors"]]


# ============================================
# HYBRID RECOMMENDER (THIS FIXES YOUR API ERROR)
# ============================================

def hybrid_recommend(user_id, book=None, n=10):

    collab = recommend_by_user(user_id, n)

    if book:
        content = recommend_by_book(book, n)
    else:
        content = pd.DataFrame()

    hybrid = pd.concat([collab, content]).drop_duplicates()

    return hybrid.head(n)["title"].tolist()


# ============================================
# OPTIONAL CLI TESTING
# ============================================

if __name__ == "__main__":

    print("\nHybrid Recommendation Test\n")

    user_id = int(input("Enter user_id: "))
    book = input("Enter book name: ")

    recs = hybrid_recommend(user_id, book)

    print("\nRecommended Books:\n")

    for r in recs:
        print(r)