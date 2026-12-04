"""Commands for standalone recommendation and calibration baselines."""

import argparse
import json

from . import CALIBRATORS, RECOMMENDERS


def add_arguments(parser):
    commands = parser.add_subparsers(dest="baseline_command", required=True)
    train = commands.add_parser("train", help="Fit a native recommendation baseline")
    train.add_argument("method", choices=RECOMMENDERS)
    train.add_argument(
        "--epochs", type=int, help="Override native epoch budget for a development run"
    )
    pred = commands.add_parser("predict", help="Export native recommendation scores and decisions")
    pred.add_argument("--checkpoint", required=True)
    pred.add_argument("--split", choices=["train", "dev", "test"], default="test")
    for command in (train, pred):
        command.add_argument("--device", default="cpu")
        command.add_argument(
            "--encoder", help="TraceDR BERT model directory or Hugging Face identifier"
        )
    fit = commands.add_parser(
        "fit-calibration", help="Fit a calibration baseline on dev predictions"
    )
    fit.add_argument("method", choices=CALIBRATORS)
    fit.add_argument(
        "--protocol",
        choices=["native", "positional"],
        default="native",
        help="native: frozen 4800/600 baseline roles; positional: dev first5400/last600",
    )
    fit.add_argument("--predictions", required=True)
    cal = commands.add_parser(
        "calibrate", help="Apply a fitted baseline with the decision set frozen"
    )
    cal.add_argument("--checkpoint", required=True)
    cal.add_argument("--predictions", required=True)
    cal.add_argument("--split", choices=["dev", "test"], default="test")
    ev = commands.add_parser(
        "evaluate", help="Evaluate native decisions and frozen-domain calibration"
    )
    ev.add_argument("--predictions", required=True)
    ev.add_argument("--split", choices=["train", "dev", "test"], default="test")
    for command in (train, pred, fit, cal, ev):
        command.add_argument("--dataset", required=True)
        command.add_argument(
            "--config", help="Explicit dataset manifest pin, required for rebuilt datasets"
        )
        if command is not ev:
            command.add_argument("--output", required=True)


def run(args):
    if args.baseline_command == "train":
        from .recommendation.runner import train as run

        print(
            run(
                args.method,
                args.dataset,
                args.output,
                args.device,
                args.encoder,
                args.epochs,
                config_path=args.config,
            )
        )
    elif args.baseline_command == "predict":
        from .recommendation.runner import predict as run

        run(
            args.dataset,
            args.checkpoint,
            args.split,
            args.output,
            args.device,
            args.encoder,
            config_path=args.config,
        )
    elif args.baseline_command == "fit-calibration":
        from .calibration.runner import fit as run

        print(
            run(
                args.method,
                args.dataset,
                args.predictions,
                args.output,
                args.protocol,
                config_path=args.config,
            )
        )
    elif args.baseline_command == "calibrate":
        from .calibration.runner import predict as run

        run(
            args.dataset,
            args.checkpoint,
            args.predictions,
            args.split,
            args.output,
            config_path=args.config,
        )
    else:
        from .metrics import evaluate

        print(
            json.dumps(
                evaluate(args.dataset, args.predictions, args.split, config_path=args.config),
                indent=2,
            )
        )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="calimed baseline")
    add_arguments(parser)
    return run(parser.parse_args(argv))
