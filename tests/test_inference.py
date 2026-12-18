import unittest
from inference.model import dataset, train
from inference.runner import run


class InferenceTests(unittest.TestCase):
    def test_learns_synthetic_pattern(self):
        weights = train(dataset(300, 1))
        rows = dataset(100, 2)
        predictions, _ = run(weights, [x for x, _ in rows], 1, 16)
        accuracy = sum(int(p >= .5) == y for p, (_, y) in zip(predictions, rows)) / len(rows)
        self.assertGreater(accuracy, .8)

    def test_parallel_matches_serial(self):
        weights = train(dataset(50, 1))
        features = [x for x, _ in dataset(25, 2)]
        serial, _ = run(weights, features, 1, 4)
        parallel, _ = run(weights, features, 2, 4)
        self.assertEqual(serial, parallel)

    def test_invalid_batch(self):
        with self.assertRaises(ValueError):
            run([0, 1, 1], [], 1, 0)
