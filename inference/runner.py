"""Batch inference across local worker processes."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from .model import predict_batch


def run(weights, features, workers=2, batch_size=64):
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch size must be positive")
    batches = [(weights, features[i:i + batch_size]) for i in range(0, len(features), batch_size)]
    start = perf_counter()
    if workers == 1:
        results = list(map(predict_batch, batches))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(predict_batch, batches))
    elapsed = perf_counter() - start
    return [p for batch in results for p in batch], elapsed
