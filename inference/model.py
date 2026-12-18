"""A small learned logistic model for synthetic industrial readings."""
import math
import random


def probability(weights, features):
    z = weights[0] + sum(w * x for w, x in zip(weights[1:], features))
    return 1 / (1 + math.exp(-max(-60, min(60, z))))


def dataset(count, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        temperature = rng.uniform(-2, 2)
        vibration = rng.uniform(-2, 2)
        label = int(temperature * .8 + vibration * 1.2 + rng.gauss(0, .35) > .7)
        rows.append(([temperature, vibration], label))
    return rows


def train(rows, epochs=100, rate=.05):
    weights = [0., 0., 0.]
    for _ in range(epochs):
        for features, label in rows:
            error = probability(weights, features) - label
            weights[0] -= rate * error
            for i, x in enumerate(features, 1):
                weights[i] -= rate * error * x
    return weights


def predict_batch(task):
    weights, features = task
    return [probability(weights, row) for row in features]
