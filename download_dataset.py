from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DEST = Path(__file__).resolve().parent / "data"
TARGET = DEST / "ml-1m"

def main():
    DEST.mkdir(exist_ok=True)
    if all((TARGET / name).exists() for name in ["movies.dat", "ratings.dat", "users.dat"]):
        print("MovieLens 1M is already downloaded.")
        return
    print("Downloading MovieLens 1M from GroupLens...")
    try:
        with urlopen(URL, timeout=60) as response:
            archive_data = response.read()
    except Exception as exc:
        raise SystemExit(f"Download failed: {exc}\nCheck your internet connection and try again.")
    print("Extracting dataset...")
    with ZipFile(BytesIO(archive_data)) as archive:
        archive.extractall(DEST)
    if not all((TARGET / name).exists() for name in ["movies.dat", "ratings.dat", "users.dat"]):
        raise SystemExit("The archive was extracted, but expected files were not found.")
    print(f"Dataset ready at: {TARGET}")

if __name__ == "__main__":
    main()
