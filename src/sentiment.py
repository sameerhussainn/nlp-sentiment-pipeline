"""Sentiment classification from scratch. Stdlib only.

Personal showcase project: tokenisation, a TF-IDF-style vocabulary,
multinomial Naive Bayes implemented by hand, train/test split and
precision/recall/F1 — no ML libraries, so every step is visible.
"""
from __future__ import annotations
import argparse, csv, math, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

STOPWORDS = {"the", "a", "an", "and", "or", "is", "it", "this", "that",
             "i", "was", "for", "of", "to", "in", "on", "with"}

def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z']+", text.lower())
            if t not in STOPWORDS and len(t) > 1]

class NaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_counts: Counter = Counter()
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()

    def fit(self, texts: list[str], labels: list[str]) -> "NaiveBayes":
        for text, label in zip(texts, labels):
            self.class_counts[label] += 1
            for tok in tokenize(text):
                self.word_counts[label][tok] += 1
                self.vocab.add(tok)
        return self

    def _log_prob(self, tokens: list[str], label: str) -> float:
        total_docs = sum(self.class_counts.values())
        logp = math.log(self.class_counts[label] / total_docs)
        denom = sum(self.word_counts[label].values()) + self.alpha * len(self.vocab)
        for tok in tokens:
            if tok in self.vocab:
                logp += math.log((self.word_counts[label][tok] + self.alpha) / denom)
        return logp

    def predict(self, text: str) -> str:
        tokens = tokenize(text)
        return max(self.class_counts, key=lambda c: self._log_prob(tokens, c))

    def predict_many(self, texts: list[str]) -> list[str]:
        return [self.predict(t) for t in texts]

def metrics(y_true: list[str], y_pred: list[str]) -> dict:
    labels = sorted(set(y_true) | set(y_pred))
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    result = {"accuracy": correct / len(y_true) if y_true else 0.0, "per_label": {}}
    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result["per_label"][label] = {"precision": precision, "recall": recall, "f1": f1}
    return result

def load_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [r["text"] for r in rows], [r["label"] for r in rows]

def split(texts, labels, test_ratio=0.25, seed=42):
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    cut = int(len(idx) * (1 - test_ratio))
    train, test = idx[:cut], idx[cut:]
    pick = lambda ids, data: [data[i] for i in ids]
    return pick(train, texts), pick(train, labels), pick(test, texts), pick(test, labels)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train/evaluate a from-scratch Naive Bayes sentiment model.")
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data" / "sample_sentiment.csv"))
    ap.add_argument("--predict", help="Classify a single sentence after training on all data")
    args = ap.parse_args(argv)

    texts, labels = load_dataset(args.data)
    x_train, y_train, x_test, y_test = split(texts, labels)
    model = NaiveBayes().fit(x_train, y_train)
    m = metrics(y_test, model.predict_many(x_test))
    print(f"Dataset: {len(texts)} examples | train {len(x_train)} | test {len(x_test)}")
    print(f"Accuracy: {m['accuracy']:.2%}")
    for label, s in m["per_label"].items():
        print(f"  {label:<9} precision {s['precision']:.2f}  recall {s['recall']:.2f}  F1 {s['f1']:.2f}")
    if args.predict:
        full = NaiveBayes().fit(texts, labels)
        print(f"\n{args.predict!r} -> {full.predict(args.predict)}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
