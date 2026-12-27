import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sentiment import NaiveBayes, tokenize, metrics, load_dataset, split

class TestTokenize(unittest.TestCase):
    def test_lowercase_and_stopwords(self):
        self.assertEqual(tokenize("The Movie was GREAT"), ["movie", "great"])

class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = NaiveBayes().fit(
            ["great excellent love", "wonderful happy great",
             "terrible awful hate", "boring bad terrible"],
            ["positive", "positive", "negative", "negative"])

    def test_predicts_both_classes(self):
        self.assertEqual(self.model.predict("excellent and great"), "positive")
        self.assertEqual(self.model.predict("awful and boring"), "negative")

    def test_unknown_words_do_not_crash(self):
        self.assertIn(self.model.predict("zzz qqq"), {"positive", "negative"})

class TestMetricsAndData(unittest.TestCase):
    def test_perfect_metrics(self):
        m = metrics(["positive", "negative"], ["positive", "negative"])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["per_label"]["positive"]["f1"], 1.0)

    def test_bundled_dataset_learns(self):
        data = Path(__file__).resolve().parents[1] / "data" / "sample_sentiment.csv"
        texts, labels = load_dataset(data)
        self.assertEqual(len(texts), 24)
        x_train, y_train, x_test, y_test = split(texts, labels)
        model = NaiveBayes().fit(x_train, y_train)
        acc = metrics(y_test, model.predict_many(x_test))["accuracy"]
        self.assertGreaterEqual(acc, 0.8)

if __name__ == "__main__":
    unittest.main()
