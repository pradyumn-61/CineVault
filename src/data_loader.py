from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ml-1m"

def load_movielens():
    movies_path = DATA_DIR / "movies.dat"
    ratings_path = DATA_DIR / "ratings.dat"
    users_path = DATA_DIR / "users.dat"
    missing = [p.name for p in [movies_path, ratings_path, users_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset files: " + ", ".join(missing))

    movies = pd.read_csv(
        movies_path, sep="::", engine="python", encoding="latin-1",
        names=["movie_id", "title", "genres"]
    )
    ratings = pd.read_csv(
        ratings_path, sep="::", engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )
    users = pd.read_csv(
        users_path, sep="::", engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"]
    )
    movies["movie_id"] = movies["movie_id"].astype(int)
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    users["user_id"] = users["user_id"].astype(int)
    return movies, ratings, users
