import os
import tempfile
import unittest
import main

class ProjectTests(unittest.TestCase):
    def test_training_data_has_5000_rows_and_both_labels(self):
        X, y = main.load_data()
        self.assertEqual(X.shape, (5000, 5))
        self.assertEqual(set(y.tolist()), {0, 1})

    def test_model_trains_and_returns_metrics(self):
        model, metrics = main.train_model()
        self.assertIn(1, model.classes_)
        self.assertEqual(metrics['n'], 5000)
        self.assertEqual(metrics['test_n'], 1000)
        for name in ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1'):
            self.assertGreaterEqual(metrics[name], 0)
            self.assertLessEqual(metrics[name], 1)

    def test_invalid_columns_are_rejected(self):
        with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8') as f:
            f.write('bad,header\n1,0\n')
            path = f.name
        try:
            with self.assertRaises(ValueError):
                main.load_data(path)
        finally:
            os.unlink(path)

if __name__ == '__main__':
    unittest.main(verbosity=2)
