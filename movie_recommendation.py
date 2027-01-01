
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# STEP 1: Load datasets
ratings = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

# STEP 2: Data preprocessing
ratings = ratings.drop_duplicates(subset=["userId", "movieId"])

ratings["timestamp"] = pd.to_numeric(
    ratings["timestamp"], errors="coerce"
)

ratings["timestamp"] = ratings["timestamp"].fillna(
    ratings["timestamp"].median()
)

# STEP 3: Create User-Movie Rating Matrix
user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

# STEP 4: User-Based Collaborative Filtering
user_similarity = cosine_similarity(user_movie_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

# STEP 5: Item-Based Collaborative Filtering
item_similarity = cosine_similarity(user_movie_matrix.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=user_movie_matrix.columns,
    columns=user_movie_matrix.columns
)

# STEP 6: User-Based Recommendations
def recommend_user_based(user_id, top_n=5):

    similar_users = user_similarity_df[user_id].drop(
        user_id
    ).sort_values(ascending=False).head(20)

    scores = {}

    for movie_id in user_movie_matrix.columns:

        if user_movie_matrix.loc[user_id, movie_id] == 0:

            other_ratings = user_movie_matrix.loc[
                similar_users.index, movie_id
            ]

            rated = other_ratings > 0

            if rated.any():
                scores[movie_id] = np.average(
                    other_ratings[rated],
                    weights=similar_users[rated].values
                )

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]


# STEP 7: Item-Based Recommendations
def recommend_item_based(user_id, top_n=5):

    user_ratings = user_movie_matrix.loc[user_id]
    scores = {}

    for movie_id in user_movie_matrix.columns:

        if user_ratings[movie_id] == 0:

            rated_movies = user_ratings[user_ratings > 0]

            similarities = item_similarity_df.loc[
                movie_id, rated_movies.index
            ]

            denominator = np.abs(similarities).sum()

            if denominator > 0:
                predicted_rating = np.dot(
                    similarities, rated_movies
                ) / denominator

                scores[movie_id] = predicted_rating

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]



# STEP 8: Display Recommendations
def display_recommendations(user_id):

    if user_id not in user_movie_matrix.index:
        print("Invalid User ID! Please enter a valid User ID.")
        return

    print("\nUSER-BASED RECOMMENDATIONS")

    user_results = recommend_user_based(user_id)

    for movie_id, score in user_results:
        movie_name = movies.loc[
            movies["movieId"] == movie_id, "title"
        ].iloc[0]

        print(f"{movie_name} - {round(score, 2)}")

    print("\nITEM-BASED RECOMMENDATIONS")

    item_results = recommend_item_based(user_id)
    for movie_id, score in item_results:
        movie_name = movies.loc[
            movies["movieId"] == movie_id, "title"
    ].iloc[0]
        print()
        print(movie_name, "-", round(score, 2))
    
# STEP 9: Get User Input
print("\n===== MOVIE RECOMMENDATION SYSTEM =====")

try:
    user_id = int(input("Enter User ID (1 to 610): "))
    display_recommendations(user_id)

except ValueError:
    print("Please enter a valid numeric User ID.")
