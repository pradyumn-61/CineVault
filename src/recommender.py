import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

class CineVaultRecommender:
    def __init__(self, movies, ratings, users):
        self.movies = movies.copy()
        self.ratings = ratings.copy()
        self.users = users.copy()
        self.genre_columns = []
        self.genre_matrix = None
        self.knn = None
        self.regression = None
        self.regression_metrics = {}

    def fit(self):
        genre_lists = self.movies["genres"].fillna("(no genres listed)").str.split("|")
        self.genre_columns = sorted({g for genres in genre_lists for g in genres if g})
        genre_data = pd.DataFrame(0, index=self.movies.index, columns=self.genre_columns, dtype=float)
        for idx, genres in genre_lists.items():
            for genre in genres:
                if genre in genre_data.columns:
                    genre_data.loc[idx, genre] = 1.0
        self.genre_matrix = genre_data.to_numpy()

        self.knn = NearestNeighbors(metric="cosine", algorithm="brute")
        self.knn.fit(self.genre_matrix)

        cluster_count = min(8, max(2, int(np.sqrt(len(self.movies) / 100))))
        self.kmeans = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        self.movies["cluster"] = self.kmeans.fit_predict(self.genre_matrix)

        movie_stats = self.ratings.groupby("movie_id")["rating"].agg(["mean", "count"])
        self.movies = self.movies.merge(movie_stats, on="movie_id", how="left")
        self.movies["average_rating"] = self.movies["mean"].fillna(0)
        self.movies["rating_count"] = self.movies["count"].fillna(0).astype(int)
        self._fit_rating_model()
        return self

    def _fit_rating_model(self):
        data = self.ratings.merge(self.users[["user_id", "gender", "age", "occupation"]], on="user_id")
        data = data.merge(self.movies[["movie_id", "genres"]], on="movie_id")
        for genre in self.genre_columns:
            data[genre] = data["genres"].fillna("").str.split("|").apply(lambda values: int(genre in values))
        data["gender_code"] = (data["gender"] == "M").astype(int)
        feature_cols = ["age", "occupation", "gender_code"] + self.genre_columns
        X = data[feature_cols]
        y = data["rating"].astype(float)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        self.regression = LinearRegression()
        self.regression.fit(X_train, y_train)
        predictions = np.clip(self.regression.predict(X_test), 1, 5)
        self.regression_metrics = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions)))
        }
        self.feature_cols = feature_cols

    def recommend_similar(self, title, n=10):
        matches = self.movies.index[self.movies["title"] == title].tolist()
        if not matches:
            return pd.DataFrame()
        movie_index = matches[0]
        distances, indices = self.knn.kneighbors(
            self.genre_matrix[movie_index].reshape(1, -1),
            n_neighbors=min(n + 1, len(self.movies))
        )
        selected = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == movie_index:
                continue
            selected.append((idx, 1.0 - float(distance)))
            if len(selected) == n:
                break
        result = self.movies.iloc[[idx for idx, _ in selected]].copy()
        result["similarity"] = [score for _, score in selected]
        return result[["title", "genres", "cluster", "average_rating", "similarity"]]

    def recommend_for_user(self, user_id, n=10):
        user = self.users[self.users.user_id == user_id]
        if user.empty:
            return pd.DataFrame()
        seen = set(self.ratings.loc[self.ratings.user_id == user_id, "movie_id"])
        candidates = self.movies[~self.movies.movie_id.isin(seen)].copy()
        if candidates.empty:
            return candidates
        profile = user.iloc[0]
        gender_code = int(profile.gender == "M")
        rows = []
        for _, movie in candidates.iterrows():
            genres = set(str(movie.genres).split("|"))
            row = {
                "age": float(profile.age),
                "occupation": int(profile.occupation),
                "gender_code": gender_code
            }
            row.update({genre: int(genre in genres) for genre in self.genre_columns})
            rows.append(row)
        X = pd.DataFrame(rows, columns=self.feature_cols)
        candidates["predicted_rating"] = np.clip(self.regression.predict(X), 1, 5)
        candidates = candidates.sort_values(
            ["predicted_rating", "average_rating", "rating_count"],
            ascending=False
        )
        return candidates[["title", "genres", "predicted_rating", "average_rating"]].head(n)
