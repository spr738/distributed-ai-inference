import argparse
import json
from .model import dataset, train
from .runner import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    weights = train(dataset(400, 1))
    data = dataset(args.count, 2)
    predictions, elapsed = run(weights, [x for x, _ in data], args.workers, args.batch_size)
    correct = sum(int(p >= .5) == y for p, (_, y) in zip(predictions, data))
    print(json.dumps({"samples": len(data), "workers": args.workers,
                      "batch_size": args.batch_size, "seconds": round(elapsed, 4),
                      "samples_per_second": round(len(data) / max(elapsed, 1e-9), 1),
                      "synthetic_accuracy": round(correct / len(data), 4)}, indent=2))


if __name__ == "__main__":
    main()
