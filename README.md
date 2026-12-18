# Distributed AI Inference

A local multiprocess inference prototype with a trained logistic model, batched prediction and a reproducible synthetic benchmark.

## Run

Requires Python 3.10+ with no external packages.

```bash
python -m inference --workers 2 --batch-size 64 --count 1000
python -m inference --workers 1 --count 1000
python -m unittest discover -s tests -v
```

## Design

The model learns a binary pattern from synthetic temperature and vibration features. A process pool executes batches and preserves input order. The CLI reports held-out synthetic accuracy, elapsed time and throughput. Process startup is included in timing, so small jobs may run faster with one worker.

## Limitations

This is single-machine multiprocessing. It has no remote workers, durable queue or production model serving. Synthetic accuracy does not establish real industrial performance. Future work includes a model registry, distributed scheduling, load testing and validation on labelled data.
