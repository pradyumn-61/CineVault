# CineVault — Movie Recommendation System

CineVault is a machine-learning movie recommendation web application built with **Python** and **Streamlit**. It uses the MovieLens 1M dataset to demonstrate movie similarity, clustering, and rating prediction in an interactive application.

## Features

- **Discover:** select a movie and find similar titles using K-Nearest Neighbors (KNN) and genre-based features.
- **For You:** choose a MovieLens user profile and rank unseen movies using predicted ratings from a Linear Regression model.
- **Explore Clusters:** explore movie groups formed by K-Means clustering over genre features.
- **Evaluate:** run the evaluation script to calculate regression metrics on a held-out test set.

## Machine Learning Methods

| Method | Role in CineVault |
|---|---|
| K-Nearest Neighbors (KNN) | Finds movies with similar genre-feature representations. |
| K-Means | Groups movies based on their genre features. |
| Linear Regression | Estimates ratings using user attributes and movie genre features. |

These are educational baseline implementations. They are intended to demonstrate core machine-learning concepts rather than represent state-of-the-art recommendation methods.

## Tech Stack

- Python 3.10+
- Streamlit
- Pandas and NumPy
- Scikit-learn

## Project Structure

```text
CineVault/
├── app.py
├── download_dataset.py
├── evaluate_model.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── REPORT.pdf
├── data/
│   └── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py
    └── recommender.py
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/pradyumn-61/CineVault.git
cd CineVault
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download the dataset

```bash
python download_dataset.py
```

The script downloads and extracts MovieLens 1M into `data/ml-1m/`. The dataset files are not included in this repository.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Model Evaluation

Run the evaluation script from the project root:

```bash
python evaluate_model.py
```

It reports Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) for the rating-prediction baseline and prints an example recommendation output.

## Dataset

CineVault uses **MovieLens 1M**, published by GroupLens Research.

- Dataset page: https://grouplens.org/datasets/movielens/1m/
- Research group: https://grouplens.org/

Please review and follow the dataset's terms of use. The dataset is intentionally excluded from this GitHub repository; run `download_dataset.py` to obtain it.

## Limitations

- KNN compares genre-feature vectors; it does not understand plot, themes, or semantic content.
- K-Means cluster labels are arbitrary and should not be interpreted as movie quality rankings.
- Linear Regression is a simple baseline and may not capture complex user preferences.
- Recommendations depend on the available MovieLens user profiles and historical ratings.
- MovieLens 1M is a historical dataset and does not represent all current releases.

## License

The source code in this repository is provided under the MIT License. The MovieLens dataset is distributed separately by GroupLens Research and is not covered by this repository's code license.
