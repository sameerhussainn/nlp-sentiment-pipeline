# NLP Sentiment Pipeline

Sentiment classification implemented from scratch in pure Python — tokenisation, multinomial Naive Bayes, train/test split, and precision/recall/F1 — with no ML libraries, so every step of the pipeline is visible and explainable.

> Personal showcase project. The bundled dataset is a tiny synthetic sample written for this repo; it demonstrates the pipeline, not a production model.

## What it does
- Tokenises text (lowercasing, stopword removal)
- Trains a multinomial Naive Bayes classifier with Laplace smoothing, implemented by hand
- Splits data into train/test with a fixed seed for reproducibility
- Reports accuracy and per-class precision, recall and F1
- Classifies a single sentence from the CLI

## Stack
Python 3.10+, standard library only.

## Run it
```bash
python3 src/sentiment.py
python3 src/sentiment.py --predict "great excellent service I love it"
```

## Example output
```
Dataset: 24 examples | train 18 | test 6
Accuracy: 100.00%
  negative  precision 1.00  recall 1.00  F1 1.00
  positive  precision 1.00  recall 1.00  F1 1.00

'great excellent service I love it' -> positive
```
The sample data is small and clean, so treat the score as a pipeline sanity check, not a benchmark. Point `--data` at a larger labelled CSV (`text,label`) to see realistic numbers.

## Architecture
```
data/sample_sentiment.csv   tiny synthetic labelled dataset
src/sentiment.py            tokenize -> NaiveBayes.fit/predict -> metrics -> CLI
tests/test_sentiment.py     unittest suite (tokeniser, model, metrics, data)
```

## Tests
```bash
python3 -m unittest discover -s tests -v
```

## What it demonstrates
NLP fundamentals, probabilistic classification maths (log-probabilities, smoothing), honest evaluation methodology, and unit testing.

## Licence
MIT — see [LICENSE](LICENSE).
