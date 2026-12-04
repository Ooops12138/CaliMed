"""Command-line interface for data preparation, training, prediction and evaluation."""

import argparse
import json

from .baselines.cli import add_arguments as baseline_arguments
from .baselines.cli import run as run_baseline
from .variants import CAL_VARIANTS, REC_VARIANTS


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="calimed",
        description="CaliMed research pipeline (baseline: calimed baseline --help)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser(
        "build-dataset",
        help="Build the chronological 888-drug dataset from raw hospital tables",
    )
    for name in ("raw", "cohort", "mapping", "resources", "config", "output"):
        build.add_argument("--" + name, required=True)
    resources = commands.add_parser("build-resources", help="Build DDI and molecular resources")
    for name in ("drugbank", "smiles", "ddi", "drug-atc", "drugbank-atc", "output"):
        resources.add_argument("--" + name, required=True)
    encode = commands.add_parser("encode", help="Encode patient/drug text using ClinicalBERT")
    for name in ("dataset", "encoder", "config", "output"):
        encode.add_argument("--" + name, required=True)
    encode.add_argument("--device", default="cpu")
    encode.add_argument("--batch-size", type=int, default=64)
    ce_data = commands.add_parser(
        "build-ce-data", help="Build train-only positive/hard-negative pools"
    )
    rank = commands.add_parser(
        "rank", help="Score all drugs with CE and export stable Top300 features"
    )
    for command in (ce_data, rank):
        for name in ("dataset", "embeddings", "config", "output"):
            command.add_argument("--" + name, required=True)
    rank.add_argument("--model", required=True, help="Fine-tuned CE best directory")
    rank.add_argument("--device", default="cpu")
    ce_train = commands.add_parser("train-ce", help="Fine-tune the CE on one group per patient")
    for name in ("data", "model", "output"):
        ce_train.add_argument("--" + name, required=True)
    ce_train.add_argument("--device", default="cpu")
    prepare = commands.add_parser("prepare", help="Validate and prepare frozen data and features")
    prepare.add_argument("--dataset", required=True)
    prepare.add_argument("--features", required=True)
    prepare.add_argument("--config", required=True)
    prepare.add_argument("--output", required=True)
    train = commands.add_parser("train", help="Train one stage on its fixed fit/select partition")
    train.add_argument("stage", choices=["backbone", "history", "calibrator"])
    train.add_argument(
        "--variant",
        choices=REC_VARIANTS + CAL_VARIANTS,
        help="rec_main/cal_main by default; history inherits its backbone",
    )
    train.add_argument(
        "--paper-ablation",
        action="store_true",
        help="Use the paper study protocol, including the full-model reference",
    )
    train.add_argument("--data", required=True)
    train.add_argument("--checkpoint", help="Previous-stage model.pt")
    train.add_argument("--output", required=True)
    train.add_argument("--device", default="cpu")
    predict = commands.add_parser("predict", help="Export scores and the frozen recommendation set")
    predict.add_argument("--data", required=True)
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--split", choices=["train", "dev", "test"], default="test")
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", default="cpu")
    predict.add_argument("--batch-size", type=int, default=32)
    evaluate = commands.add_parser("evaluate", help="Evaluate scores against aligned frozen labels")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--split", choices=["train", "dev", "test"], default="test")
    baseline_arguments(
        commands.add_parser("baseline", help="Recommendation and calibration baselines")
    )
    args = parser.parse_args(argv)
    if args.command == "baseline":
        return run_baseline(args)
    if args.command == "build-resources":
        from .dataset.drug_resources import build_resources

        print(
            build_resources(
                args.drugbank,
                args.smiles,
                args.ddi,
                args.drug_atc,
                args.drugbank_atc,
                args.output,
            )
        )
    elif args.command == "encode":
        from .features.pipeline import encode

        print(
            encode(
                args.dataset,
                args.encoder,
                args.output,
                args.config,
                args.device,
                args.batch_size,
            )
        )
    elif args.command == "build-ce-data":
        from .features.pipeline import build_ce_data

        print(build_ce_data(args.dataset, args.embeddings, args.output, args.config))
    elif args.command == "train-ce":
        from .features.cross_encoder import train_ce

        print(train_ce(args.data, args.model, args.output, args.device))
    elif args.command == "rank":
        from .features.pipeline import rank

        print(
            rank(
                args.dataset,
                args.embeddings,
                args.model,
                args.output,
                args.config,
                args.device,
            )
        )
    elif args.command == "build-dataset":
        from .dataset.build import build_dataset

        print(
            build_dataset(
                args.raw,
                args.cohort,
                args.mapping,
                args.resources,
                args.output,
                args.config,
            )
        )
    elif args.command == "prepare":
        from .data import prepare

        prepare(args.dataset, args.features, args.output, args.config)
    elif args.command == "train":
        if args.stage != "backbone" and args.checkpoint is None:
            parser.error(f"train {args.stage} requires --checkpoint")
        if args.stage == "backbone" and args.checkpoint is not None:
            parser.error("train backbone starts from scratch; omit --checkpoint")
        allowed = CAL_VARIANTS if args.stage == "calibrator" else REC_VARIANTS
        if args.variant is not None and args.variant not in allowed:
            parser.error("--variant does not match the training stage")
        from .training import train_calibrator, train_recommender

        if args.stage == "calibrator":
            result = train_calibrator(
                args.data,
                args.checkpoint,
                args.output,
                args.device,
                variant=args.variant or "cal_main",
                paper_ablation=args.paper_ablation,
            )
        else:
            result = train_recommender(
                args.data,
                args.output,
                args.stage,
                args.checkpoint,
                args.device,
                variant=args.variant,
                paper_ablation=args.paper_ablation,
            )
        print(result)
    elif args.command == "predict":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        from .inference import predict

        predict(
            args.data,
            args.checkpoint,
            args.split,
            args.output,
            args.device,
            args.batch_size,
        )
    else:
        from .inference import evaluate

        print(json.dumps(evaluate(args.data, args.predictions, args.split), indent=2))
