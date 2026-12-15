# Sentiment analysis of Amazon customer reviews

How well can a review's headline and body predict its star rating? I plan to
compare predictions across Beauty, Sports, Apparel and Electronics, keeping all
five ratings as separate classes.

## First step

Before fitting a model, I want to check how often each rating appears and
how long reviews tend to be in each category. These checks can help explain
why a classifier might perform differently across categories.

[analyze_reviews.py](analyze_reviews.py) reads a CSV, checks ratings and combines
each headline with its review body. It keeps punctuation and words like “not”
when cleaning the text. The output shows counts for each star rating and the
average number of words per review, including the headline.

[sample_reviews.csv](sample_reviews.csv) contains 20 fictional reviews in the
Amazon Customer Reviews format. They are only for testing the code. No Amazon
data has been downloaded and no model has been trained in this example.

## Run locally

Use Python 3.9 or newer from the project folder. No extra packages are required.

```bash
python3 analyze_reviews.py
python3 -m unittest -v
```

The [tests](test_reviews.py) check all five ratings, invalid inputs, text cleaning
and the summary of the sample file.

To try a different sample, run `python3 analyze_reviews.py your_file.csv`.
The CSV needs four columns called `product_category`, `star_rating`,
`review_headline` and `review_body`. Each row needs a category, an integer
rating from 1 to 5 and text in at least one of the two review fields.
