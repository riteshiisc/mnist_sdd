"""Entry point: python main.py <pipeline> [--config config.yaml] [--image path]"""
from __future__ import annotations

import argparse

import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST Dense Network — SDD project")
    parser.add_argument("pipeline", choices=["train", "infer", "tune"], help="Pipeline to run")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--image", help="Image path (required for infer pipeline)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.pipeline == "train":
        from src.train import train
        train(cfg)

    elif args.pipeline == "infer":
        if not args.image:
            parser.error("--image is required for the infer pipeline")
        from src.infer import predict
        label, probs = predict(args.image, cfg)
        print(f"Predicted digit: {label}")
        for i, p in enumerate(probs.tolist()):
            bar = "#" * int(p * 40)
            print(f"  {i}: {p:.4f}  {bar}")

    elif args.pipeline == "tune":
        from src.tune import tune
        tune(cfg)


if __name__ == "__main__":
    main()
