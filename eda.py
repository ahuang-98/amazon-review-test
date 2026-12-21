"""Run the eda step from the project root."""
from pathlib import Path

from amazon_review_sentiment.eda import run

if __name__ == "__main__":
    run(Path.cwd())
