import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Load data
books = pd.read_csv("data/books.csv")

# Fill missing values
books["authors"] = books["authors"].fillna("")
books["title"] = books["title"].fillna("")

# Combine features
books["features"] = books["title"] + " " + books["authors"]

# Convert text to vectors
vectorizer = CountVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(books["features"])

# Compute similarity
similarity = cosine_similarity(matrix)


# THIS FUNCTION IS REQUIRED
def content_recommend(book_name, top_n=5):

    book_name = book_name.lower()

    if book_name not in books["title"].str.lower().values:
        return ["Book not found"]

    idx = books[books["title"].str.lower() == book_name].index[0]

    scores = list(enumerate(similarity[idx]))

    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []

    for i in scores[1:top_n+1]:
        recommendations.append(books.iloc[i[0]]["title"])

    return recommendations