from src.data_loader import load_movielens
from src.recommender import CineVaultRecommender

def main():
    movies, ratings, users = load_movielens()
    model = CineVaultRecommender(movies, ratings, users).fit()
    print("Linear Regression rating-prediction evaluation")
    for metric, value in model.regression_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nExample content-based recommendations for Toy Story (1995):")
    print(model.recommend_similar("Toy Story (1995)", 10).to_string(index=False))

if __name__ == "__main__":
    main()
