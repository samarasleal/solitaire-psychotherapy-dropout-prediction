import argparse
import importlib.metadata
import json
import logging
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def table_arguments(parser):
    parser.add_argument("--table", type=Path, required=True, help="Input .xlsx or .csv table")
    parser.add_argument("--embedding-root", type=Path, help="Base for relative embedding paths (default: table directory)")
    parser.add_argument("--engagement", type=Path, help="Session-level engagement table")


def training_arguments(parser, default_batch_size=None, default_epochs=None):
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=default_batch_size)
    parser.add_argument("--epochs", type=positive_int, default=default_epochs)
    parser.add_argument("--exclude", nargs="*", default=["2"], help="Excluded patient IDs (default: 2; empty list disables)")
    table_arguments(parser)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SOLITAIRE CBMS research workflows")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Run a conference experiment with patient-held-out evaluation")
    evaluate.add_argument("preset", choices=["exp1-gru", "exp1-mlp", "exp2-gru", "exp3-eng"])
    evaluate.add_argument("--output", type=Path, required=True, help="New directory for results")
    training_arguments(evaluate)
    train = commands.add_parser("train", help="Fit a neural model on the supplied cohort and save a checkpoint")
    train.add_argument("--features", choices=["embeddings", "acoustic", "engagement"], default="acoustic")
    train.add_argument("--model", choices=["GRU", "LSTM", "TRANSFORMER"], default="GRU")
    train.add_argument("--calibration", choices=["fixed", "f2", "quant"], default="f2")
    train.add_argument("--rule", choices=["fixed", "2Session", "Consec", "30perc"], default="30perc")
    train.add_argument("--output", type=Path, required=True)
    training_arguments(train, default_batch_size=40, default_epochs=10)
    predict = commands.add_parser("predict", help="Score precomputed features from a saved checkpoint")
    table_arguments(predict)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    prep = commands.add_parser("prepare", help="Apply existing label or engagement transformations")
    prep.add_argument("kind", choices=["horizon2", "hazard", "engagement"])
    prep.add_argument("--table", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        execute(args)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.exit(1, f"solitaire: {error}\n")


def execute(args):
    import pandas as pd

    from .data import load_sessions, read_table

    if args.command == "prepare":
        from .preparation import create_hazard_df, create_horizon2, engagement_long_from_wide

        frame = read_table(args.table)
        if args.kind == "engagement":
            for col in [f"Recording{i}_Date" for i in range(1, 9)]:
                if col in frame:
                    frame[col] = pd.to_datetime(frame[col])
        transform = {"hazard": create_hazard_df, "horizon2": create_horizon2, "engagement": engagement_long_from_wide}
        output = transform[args.kind](frame)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".csv":
            output.to_csv(args.output, index=False)
        else:
            output.to_excel(args.output, index=False)
        return
    import torch

    from .experiments import FEATURES, PRESETS, run_experiment
    from .neural import fit_model, load_model, make_loader, patient_decision, save_model, score, seed_run

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and not (args.command == "evaluate" and args.preset == "exp1-mlp") else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    if args.command != "predict":
        seed_run(args.seed, device)
    if args.command == "evaluate":
        if args.preset == "exp3-eng" and args.engagement is None:
            raise ValueError("exp3-eng requires --engagement")
        if args.preset == "exp1-mlp" and (args.epochs or args.batch_size):
            raise ValueError("MLP does not use --epochs or --batch-size")
        _, batch_size, epochs, _ = PRESETS[args.preset]
        args.batch_size = args.batch_size or batch_size
        args.epochs = args.epochs or epochs
        args.output.mkdir(parents=True)
        run_experiment(args, device)
        metadata(args.output / "run.json", args, device)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        tabs = FEATURES[args.features]
        if args.engagement is not None and args.features != "engagement":
            raise ValueError("--engagement requires --features engagement")
        frame = load_sessions(args.table, tab_cols=tabs, embedding_root=args.embedding_root,
                              engagement=args.engagement, exclude=args.exclude)
        model, tau = fit_model(frame, tabs, batch_size=args.batch_size, epochs=args.epochs, calibration=args.calibration,
                               device=device, cache={}, model_name=args.model)
        save_model(args.output, model, args.model, tabs, tau, args.rule)
        metadata(args.output.with_suffix(args.output.suffix + ".json"), args, device)
        return
    model, bundle = load_model(args.checkpoint, device)
    frame = load_sessions(args.table, tab_cols=bundle["tab_cols"], embedding_root=args.embedding_root,
                          engagement=args.engagement, training=False)
    frame = frame.drop(columns=["y_h2"], errors="ignore").sort_values("Session").reset_index(drop=True)
    output = frame[["Patient_ID", "Session"]].copy()
    output["probability"] = score(model, make_loader(frame, bundle["tab_cols"], 32, {}), device)
    output["threshold"] = bundle["tau"]
    for _, rows in output.groupby("Patient_ID", sort=False):
        risk, decision = patient_decision(rows.probability.to_numpy(), bundle["tau"], bundle["rule"])
        output.loc[rows.index, ["patient_risk", "patient_alert"]] = risk, decision
    output["patient_alert"] = output.patient_alert.astype(int)
    output.to_csv(args.output, index=False)


def metadata(path, args, device):
    packages = ["solitaire-cbms", "numpy", "torch", "pandas", "scikit-learn", "matplotlib", "openpyxl"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    run = {**vars(args), "resolved_device": device, "versions": versions}
    path.write_text(json.dumps(run, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
