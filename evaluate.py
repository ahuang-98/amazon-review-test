"""Run the evaluate step from the project root."""
from pathlib import Path

from amazon_review_sentiment.evaluate import run

if __name__ == "__main__":
    run(Path.cwd())
