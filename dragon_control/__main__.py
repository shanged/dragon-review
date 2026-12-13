"""Run `python -m dragon_control --help` from the project directory."""

import argparse
import json
import os
import sys
from pathlib import Path

from .io import read_json


def main():
    parser = argparse.ArgumentParser(description="Auditable dragon prediction pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check local prerequisites without printing secrets")
    sub.add_parser("configure-key", help="Save the Riot key with hidden input; no PowerShell script needed")
    sampler = sub.add_parser("sample-seeds", help="Freeze a public NA rank-stratified seed sample")
    sampler.add_argument("--config", default="configs/pilot.json")
    sampler.add_argument("--output", default="seeds.local.json")
    inspect = sub.add_parser("inspect-cache", help="Inspect raw pilot fields and patches without approving labels")
    inspect.add_argument("--data", default="data")
    inspect.add_argument("--output", default="results/pilot-inspection.json")
    audit = sub.add_parser("export-audit", help="Export opportunity records for manual labeling review")
    audit.add_argument("--dataset", default="data/processed/dataset-v1.json")
    audit.add_argument("--output", default="results/annotation-audit.csv")
    collect_parser = sub.add_parser("collect", help="Collect NA ranked solo/duo matches")
    collect_parser.add_argument("--config", default="configs/pilot.json")
    collect_parser.add_argument("--seeds", default="seeds.local.json")
    collect_parser.add_argument("--data", default="data")
    build_parser = sub.add_parser("build", help="Build features/labels and full exclusion audit")
    build_parser.add_argument("--config", default="configs/pilot.json")
    build_parser.add_argument("--data", default="data")
    build_parser.add_argument("--output", default="data/processed/dataset-v1.json")
    build_parser.add_argument("--synthetic", action="store_true")
    split_parser = sub.add_parser("split", help="Freeze chronological match splits once")
    split_parser.add_argument("--dataset", default="data/processed/dataset-v1.json")
    split_parser.add_argument("--output", default="data/manifests/splits-v1.json")
    split_parser.add_argument("--development-only",action="store_true",help="Create pilot train/validation only; no final test cohort")
    review=sub.add_parser("review-labels",help="Prepare provisional real-data traces without approving production rules")
    review.add_argument("--config",default="configs/review-16.22.json")
    review.add_argument("--data",default="data")
    review.add_argument("--output",required=True)
    plots=sub.add_parser("development-figures",help="Plot pilot validation scores, input staleness, and a real position snapshot")
    plots.add_argument("--dataset",default="data/processed/pilot-16.22-v1.json")
    plots.add_argument("--splits",default="data/manifests/pilot-development-v1.json")
    plots.add_argument("--run",default="artifacts/pilot-development-v1")
    plots.add_argument("--data",default="data")
    plots.add_argument("--output",required=True)
    for name in ("train", "evaluate", "report"):
        item = sub.add_parser(name)
        item.add_argument("--dataset", default="data/processed/dataset-v1.json")
        item.add_argument("--splits", default="data/manifests/splits-v1.json")
        item.add_argument("--run", default="artifacts/run-v1")
        if name != "report":
            item.add_argument("--synthetic", action="store_true")
        if name == "train":
            item.add_argument("--experiments", default="configs/experiments.json")
        if name == "evaluate":
            item.add_argument("--bootstrap-replicates", type=int, default=2000)
    smoke = sub.add_parser("smoke", help="Verify the ENTIRE workflow on clearly synthetic fixtures")
    smoke.add_argument("--output", required=True, help="New, unused directory for synthetic checks")
    smoke.add_argument("--ml", action="store_true", help="Also train, evaluate, and generate analysis")
    args = parser.parse_args()
    try:
        if args.command == "configure-key":
            from .credentials import configure_key
            result = configure_key()
        elif args.command == "doctor":
            import importlib.util
            from .riot import load_key
            result = {"python": sys.version.split()[0], "riot_key_configured": bool(load_key()),
                      "ml_dependencies": {m: importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "sklearn", "joblib")},
                      "seeds_configured": Path("seeds.local.json").exists(),
                      "rules_verified": read_json("configs/pilot.json")["rules"]["verified"]}
        elif args.command == "development-figures":
            from .charts import development_figures
            result=development_figures(read_json(args.dataset),read_json(args.splits),args.run,args.data,args.output)
        elif args.command == "review-labels":
            from .audit import prepare_review
            result=prepare_review(read_json(args.config),args.data,args.output)
        elif args.command == "inspect-cache":
            from .inspection import inspect_cache
            result = inspect_cache(args.data,args.output)
        elif args.command == "export-audit":
            from .inspection import export_audit
            result = export_audit(read_json(args.dataset),args.output)
        elif args.command == "sample-seeds":
            from .riot import sample_seeds
            result = sample_seeds(read_json(args.config), args.output)
        elif args.command == "collect":
            from .riot import collect
            result = collect(read_json(args.config), read_json(args.seeds), args.data)
        elif args.command == "build":
            from .dataset import build
            result = build(read_json(args.config), args.data, args.output, synthetic=args.synthetic)
        elif args.command == "split":
            from .dataset import freeze_splits,freeze_development_splits
            operation=freeze_development_splits if args.development_only else freeze_splits
            result = operation(read_json(args.dataset), args.output)
        elif args.command in ("train", "evaluate", "report"):
            dataset, splits = read_json(args.dataset), read_json(args.splits)
            if args.command == "train":
                from .modeling import train
                result = train(dataset, splits, read_json(args.experiments), args.run, synthetic=args.synthetic)
            elif args.command == "evaluate":
                from .modeling import evaluate
                result = evaluate(dataset, splits, args.run, synthetic=args.synthetic, replicates=args.bootstrap_replicates)
            else:
                from .reporting import report
                result = report(dataset, splits, args.run)
        else:
            result = run_smoke(args.output, args.ml)
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


def run_smoke(output, ml=False):
    from .dataset import build, freeze_splits
    from .fixtures import write_smoke_fixtures
    root = Path(output)
    if root.exists():
        raise ValueError("Smoke output must be a new directory")
    config = read_json("configs/pilot.json")
    write_smoke_fixtures(root)
    dataset_path = root/"dataset.json"
    summary = build(config, root, dataset_path, synthetic=True)
    dataset = read_json(dataset_path)
    splits = freeze_splits(dataset, root/"splits.json")
    result = {"synthetic": True, "not_project_evidence": True, "dataset": summary}
    if ml:
        from .modeling import evaluate, predict_features, train
        from .reporting import report
        # Small search verifies plumbing without spending final-experiment compute.
        experiment = read_json("configs/experiments.json")
        experiment["knn"] = {"n_neighbors": [5], "weights": ["uniform"]}
        experiment["logistic"] = {"C": [1.0], "class_weight": [None]}
        experiment["forest"] = {"n_estimators": [20], "max_depth": [4], "min_samples_leaf": [2], "class_weight": [None]}
        result["training"] = train(dataset, splits, experiment, root/"run", synthetic=True)
        result["evaluation"] = evaluate(dataset, splits, root/"run", synthetic=True, replicates=200)
        result["report"] = report(dataset, splits, root/"run")
        result["inference_checked"] = len(predict_features(root/"run", [dataset["rows"][0]["features"]])) == 1
    return result


if __name__ == "__main__":
    raise SystemExit(main())
