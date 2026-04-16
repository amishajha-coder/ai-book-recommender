import pandas as pd
from surprise import Dataset, Reader, SVD

# Load data
ratings = pd.read_csv("data/ratings.csv")
books = pd.read_csv("data/books.csv")

# Prepare surprise dataset
reader = Reader(rating_scale=(1,5))
data = Dataset.load_from_df(
    ratings[["user_id", "book_id", "rating"]],
    reader
)

trainset = data.build_full_trainset()

# Train model
model = SVD()
model.fit(trainset)


# REQUIRED FUNCTION
def collaborative_recommend(user_id, top_n=5):

    all_books = books["book_id"].tolist()

    predictions = []

    for book_id in all_books:
        pred = model.predict(user_id, book_id)
        predictions.append((book_id, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)

    recommended_books = []

    for book_id, score in predictions[:top_n]:
        title = books[books["book_id"] == book_id]["title"].values[0]
        recommended_books.append(title)

    return recommended_books