"""Generate report-ready visualizations for CineVault.

Run from the CineVault folder:
    python visualize_results.py

Charts are written to the ``visualizations`` subfolder.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.data_loader import load_movielens
from src.recommender import CineVaultRecommender


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "visualizations"
OUTPUT_DIR.mkdir(exist_ok=True)

NAVY = "#14243A"
BLUE = "#176B87"
TEAL = "#42A5A3"
GOLD = "#F2B544"
GRAY = "#66788A"


def setup_plot(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=NAVY, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=GRAY)
    ax.set_ylabel(ylabel, color=GRAY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#D5E0E8")
    ax.tick_params(colors=GRAY)
    ax.grid(axis="y", color="#EAF0F4", linewidth=0.8)
    ax.set_axisbelow(True)


def build_regression_features(movies, ratings, users):
    """Build the same predictors used by CineVault's rating model."""
    genre_lists = movies["genres"].fillna("(no genres listed)").str.split("|")
    genre_columns = sorted({genre for genres in genre_lists for genre in genres if genre})

    data = ratings.merge(
        users[["user_id", "gender", "age", "occupation"]], on="user_id"
    ).merge(movies[["movie_id", "genres"]], on="movie_id")

    genres_per_rating = data["genres"].fillna("").str.split("|")
    for genre in genre_columns:
        data[genre] = [int(genre in movie_genres) for movie_genres in genres_per_rating]
    data["gender_code"] = (data["gender"] == "M").astype(int)
    feature_columns = ["age", "occupation", "gender_code"] + genre_columns
    return data, feature_columns


def plot_cluster_sizes(engine):
    counts = engine.movies["cluster"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    bars = ax.bar(counts.index.astype(str), counts.values, color=BLUE, width=0.66)
    setup_plot(ax, "Movie catalog by K-means cluster", "Cluster ID", "Number of movies")
    ax.bar_label(bars, padding=4, fontsize=9, color=NAVY)
    ax.set_ylim(0, counts.max() * 1.16)
    fig.savefig(OUTPUT_DIR / "cluster_sizes.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_genre_distribution(movies):
    genre_counts = {}
    for genres in movies["genres"].fillna("").str.split("|"):
        for genre in genres:
            if genre and genre != "(no genres listed)":
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
    values = pd.Series(genre_counts).sort_values().tail(12)

    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    bars = ax.barh(values.index, values.values, color=TEAL)
    setup_plot(ax, "Most common movie genres", "Movies tagged with genre", "Genre")
    ax.grid(axis="x", color="#EAF0F4", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.bar_label(bars, padding=4, fontsize=8, color=NAVY)
    fig.savefig(OUTPUT_DIR / "genre_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_knn_similarities(engine, title="Toy Story (1995)", top_n=10):
    results = engine.recommend_similar(title, n=top_n)
    if results.empty:
        raise ValueError(f"Movie not found in the catalog: {title}")
    results = results.sort_values("similarity", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    bars = ax.barh(results["title"], results["similarity"], color=BLUE)
    setup_plot(ax, f"Closest genre matches for {title}", "Cosine similarity", "Recommended movie")
    ax.set_xlim(0, 1.08)
    ax.grid(axis="x", color="#EAF0F4", linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in results["similarity"]], padding=4, fontsize=8, color=NAVY)
    fig.savefig(OUTPUT_DIR / "knn_similarity.png", dpi=220, bbox_inches="tight")
    results.to_csv(OUTPUT_DIR / "knn_recommendation_data.csv", index=False)
    plt.close(fig)


def plot_actual_vs_predicted(data, feature_columns):
    """Train/evaluate with CineVault's 80/20 seed, then chart held-out ratings."""
    X_train, X_test, y_train, y_test = train_test_split(
        data[feature_columns], data["rating"].astype(float),
        test_size=0.2, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    predictions = np.clip(model.predict(X_test), 1, 5)
    actual = y_test.to_numpy()

    fig, ax = plt.subplots(figsize=(7.2, 6), constrained_layout=True)
    ax.hexbin(actual, predictions, gridsize=35, mincnt=1, cmap="Blues", linewidths=0)
    ax.plot([1, 5], [1, 5], linestyle="--", linewidth=1.5, color=GOLD, label="Perfect prediction")
    setup_plot(ax, "Predicted versus actual ratings", "Actual rating", "Predicted rating")
    ax.set_xlim(1, 5)
    ax.set_ylim(1, 5)
    ax.set_xticks(range(1, 6))
    ax.set_yticks(range(1, 6))
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_rating_distribution(ratings):
    counts = ratings["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    bars = ax.bar(counts.index.astype(str), counts.values, color=GOLD, width=0.66)
    setup_plot(ax, "Distribution of MovieLens ratings", "Rating (1 to 5 stars)", "Number of ratings")
    ax.bar_label(bars, labels=[f"{n:,}" for n in counts.values], padding=4, fontsize=8, color=NAVY)
    ax.set_ylim(0, counts.max() * 1.16)
    fig.savefig(OUTPUT_DIR / "rating_distribution.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    movies, ratings, users = load_movielens()
    engine = CineVaultRecommender(movies, ratings, users).fit()
    data, feature_columns = build_regression_features(movies, ratings, users)

    plot_cluster_sizes(engine)
    plot_genre_distribution(movies)
    plot_knn_similarities(engine)
    plot_actual_vs_predicted(data, feature_columns)
    plot_rating_distribution(ratings)

    print(f"Saved five report-ready charts to: {OUTPUT_DIR}")
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"- {path.name}")


if __name__ == "__main__":
    main()
