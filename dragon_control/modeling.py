"""Validation-only model search; explicit frozen test release; reusable inference.

ML dependencies are imported here only, so collecting/annotating never needs them.
"""

from collections import Counter
import platform
from pathlib import Path

from .annotation import LABELS, DataQualityError
from .io import file_sha256, fingerprint, read_json, utc_now, write_json


def dependencies():
    try:
        import joblib
        import numpy as np
        import sklearn
        return joblib, np, sklearn
    except ImportError as error:
        raise RuntimeError("Install requirements.txt in the project environment to train/evaluate") from error


def verify_inputs(dataset, splits, *, synthetic=False):
    actual = fingerprint({"config": dataset["config"], "synthetic": dataset["synthetic"], "rows": dataset["rows"]})
    if actual != dataset["dataset_sha256"] or splits["dataset_sha256"] != actual:
        raise DataQualityError("Dataset content changed or split manifest belongs to a different dataset")
    if dataset["synthetic"] != synthetic or splits["synthetic"] != synthetic:
        raise DataQualityError("Synthetic/real provenance mismatch; explicitly select synthetic checks")
    cohorts = splits["cohorts"]
    expected_names={"train","validation"} if splits.get("scope")=="development_only" else {"train","validation","test"}
    if set(cohorts) != expected_names:
        raise DataQualityError("Unexpected split names for declared evaluation scope")
    flat = [mid for ids in cohorts.values() for mid in ids]
    if len(flat) != len(set(flat)) or set(flat) != {r["match_id"] for r in dataset["rows"]}:
        raise DataQualityError("Split IDs overlap, are duplicated, missing, or unknown")
    expected = fingerprint({"dataset": actual, "cohorts": cohorts})
    if splits["split_sha256"] != expected:
        raise DataQualityError("Split manifest was modified")
    rows = {name: [r for r in dataset["rows"] if r["match_id"] in set(ids)] for name, ids in cohorts.items()}
    for left, right in (("train", "validation"), ("validation", "test")):
        if right not in rows:
            continue
        if not rows[left] or not rows[right] or max(r["game_start_ms"] for r in rows[left]) >= min(r["game_start_ms"] for r in rows[right]):
            raise DataQualityError("Split cohorts are not strictly chronological")
    return rows


def require_classes(rows, name):
    if set(r["label"] for r in rows) != set(LABELS):
        raise DataQualityError(f"{name} must contain all three classes; report insufficient coverage rather than a misleading three-class score")


def metrics(y, predicted, probabilities=None):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss, recall_score
    result = {"n": len(y), "class_counts": dict(Counter(y)),
              "balanced_accuracy": float(recall_score(y, predicted, labels=list(LABELS), average="macro", zero_division=0)),
              "macro_f1": float(f1_score(y, predicted, labels=list(LABELS), average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(y, predicted)),
              "label_order": list(LABELS),
              "confusion_matrix": confusion_matrix(y, predicted, labels=list(LABELS)).tolist(),
              "per_class": classification_report(y, predicted, labels=list(LABELS), output_dict=True, zero_division=0)}
    if probabilities is not None:
        # sklearn's explicit labels are sorted internally; reorder to alphabetical.
        order = sorted(LABELS)
        columns = [LABELS.index(c) for c in order]
        result["log_loss"] = float(log_loss(y, probabilities[:, columns], labels=order))
    return result


def matrix(rows, columns, np):
    return np.asarray([[r["features"][c] for c in columns] for r in rows], dtype=float)


def ordered_probabilities(model, x, np):
    raw = model.predict_proba(x)
    values = raw[:, [list(model.classes_).index(c) for c in LABELS]]
    if not np.all(np.isfinite(values)) or not np.allclose(values.sum(axis=1), 1) or np.any(values < 0) or np.any(values > 1):
        raise DataQualityError("Invalid predicted probabilities")
    return values


def train(dataset, splits, experiment, output, *, synthetic=False):
    joblib, np, sklearn = dependencies()
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import ParameterGrid
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = verify_inputs(dataset, splits, synthetic=synthetic)
    for name in ("train", "validation"):
        require_classes(rows[name], name)
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new run directory; frozen experiments are never overwritten")
    # Validate schema before beginning an expensive search.
    ownership = dataset["rows"][0]["feature_groups"]
    selections = {}
    for name, spec in experiment["feature_sets"].items():
        missing = set(spec["groups"]) - set(ownership.values())
        excluded = set(spec.get("exclude_columns", []))
        if missing or excluded - set(ownership):
            raise ValueError(f"Unknown groups/excluded columns in feature set {name}")
        columns = sorted(c for c, group in ownership.items() if group in spec["groups"] and c not in excluded)
        if not columns:
            raise ValueError(f"Feature set {name} is empty")
        selections[name] = columns
    if not selections:
        raise ValueError("At least one feature set required")
    output.mkdir(parents=True)
    y_train = [r["label"] for r in rows["train"]]
    y_val = [r["label"] for r in rows["validation"]]
    registry, candidates = [], []
    seed = experiment["seed"]
    for family, constructor in (("majority", lambda **p: DummyClassifier(strategy="prior")),
                                ("knn", KNeighborsClassifier),
                                ("logistic", lambda **p: LogisticRegression(max_iter=3000, random_state=seed, **p)),
                                ("forest", lambda **p: RandomForestClassifier(random_state=seed, n_jobs=-1, **p))):
        for set_name, columns in selections.items():
            if family == "majority" and set_name != next(iter(selections)):
                continue
            x_train, x_val = matrix(rows["train"], columns, np), matrix(rows["validation"], columns, np)
            best = None
            for params in ParameterGrid(experiment[family] if family != "majority" else {}):
                if family == "knn" and params["n_neighbors"] > len(y_train):
                    continue
                estimator = constructor(**params)
                model = make_pipeline(StandardScaler(), estimator) if family in ("knn", "logistic") else estimator
                model.fit(x_train, y_train)
                predicted = model.predict(x_val)
                score = metrics(y_val, predicted)
                record = {"family": family, "feature_set": set_name, "parameters": params,
                          "features": columns, "validation": score}
                candidates.append(record)
                rank = (score["balanced_accuracy"], score["macro_f1"])
                if best is None or rank > best[0]:
                    best = (rank, model, record)
            if best is None:
                raise DataQualityError(f"No feasible candidate for {family}; adjust search on development data")
            _, model, record = best
            model_id = f"model_{len(registry):02d}"
            joblib.dump(model, output / f"{model_id}.joblib")
            registry.append({**record, "id": model_id, "artifact_sha256": file_sha256(output/f"{model_id}.joblib")})
    gold_pred = ["blue" if r["baseline_gold_diff"] > 0 else "red" if r["baseline_gold_diff"] < 0 else "neither" for r in rows["validation"]]
    gold = metrics(y_val, gold_pred)
    # Select among learned approaches only; report both baselines separately.
    learned = [r for r in registry if r["family"] != "majority"]
    # Stable ranking gives logistic precedence over forest over KNN on exact ties.
    simplicity = {"logistic": 2, "forest": 1, "knn": 0}
    selected = max(learned, key=lambda r: (r["validation"]["balanced_accuracy"], r["validation"]["macro_f1"], simplicity[r["family"]]))
    protocol = {"created_at": utc_now(), "synthetic": synthetic, "dataset_sha256": dataset["dataset_sha256"],
                "scope":splits.get("scope","final_evaluation"),
                "split_sha256": splits["split_sha256"], "experiment": experiment, "models": registry,
                "gold_validation": gold, "selected_id": selected["id"], "search_results": candidates,
                "selection_rule": "validation balanced accuracy, macro F1, then logistic/forest/KNN exact tie preference",
                "primary_comparison": "selected model minus gold-lead balanced accuracy; paired match bootstrap",
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__}}
    protocol["protocol_sha256"] = fingerprint(protocol)
    write_json(output / "protocol.json", protocol)
    return {"run": str(output), "candidate_count": len(candidates), "selected": selected["id"],
            "family": selected["family"], "feature_set": selected["feature_set"], "synthetic": synthetic}


def paired_bootstrap(rows, selected, gold, *, replicates=2000, seed=441):
    _, np, _ = dependencies()
    if replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    rng = np.random.default_rng(seed)
    match_ids = sorted({r["match_id"] for r in rows})
    indices = {mid: [i for i, r in enumerate(rows) if r["match_id"] == mid] for mid in match_ids}
    y = np.array([r["label"] for r in rows])
    selected, gold = np.asarray(selected), np.asarray(gold)
    values, invalid = [], 0
    def balanced(labels, predictions):
        return sum(float(np.mean(predictions[labels == c] == c)) for c in LABELS)/3
    for _ in range(replicates):
        sampled = rng.choice(len(match_ids), len(match_ids), replace=True)
        idx = [i for s in sampled for i in indices[match_ids[int(s)]]]
        if set(y[idx]) != set(LABELS):
            invalid += 1
            continue
        values.append(balanced(y[idx], selected[idx])-balanced(y[idx], gold[idx]))
    interval = np.quantile(values, [.025, .975]).tolist() if values else None
    return {"difference": balanced(y, selected)-balanced(y, gold), "interval_95": interval,
            "replicates": replicates, "valid_replicates": len(values), "missing_class_replicates": invalid,
            "interpretation": "exploratory/inconclusive" if invalid > replicates*.05 or interval is None
            else "interval excludes zero" if interval[0] > 0 or interval[1] < 0 else "interval includes zero"}


def evaluate(dataset, splits, run, *, synthetic=False, replicates=2000):
    if not dataset["synthetic"] and dataset["config"].get("data_role") in {"pilot_development", "development_expansion"}:
        raise DataQualityError("Inspected pilot data cannot be used as untouched final evaluation")
    if splits.get("scope")=="development_only":
        raise DataQualityError("Development-only pilot has no final test cohort; final evaluation is blocked")
    joblib, np, sklearn = dependencies()
    rows = verify_inputs(dataset, splits, synthetic=synthetic)["test"]
    require_classes(rows, "test")
    run = Path(run)
    protocol = read_json(run/"protocol.json")
    saved_hash = protocol.pop("protocol_sha256")
    if fingerprint(protocol) != saved_hash:
        raise DataQualityError("Frozen protocol was changed")
    if protocol["dataset_sha256"] != dataset["dataset_sha256"] or protocol["split_sha256"] != splits["split_sha256"] or protocol["synthetic"] != synthetic:
        raise DataQualityError("Protocol/data/split provenance mismatch")
    if protocol["environment"]["sklearn"] != sklearn.__version__:
        raise DataQualityError("Use the same scikit-learn version as training")
    for spec in protocol["models"]:
        if file_sha256(run/f"{spec['id']}.joblib") != spec["artifact_sha256"]:
            raise DataQualityError("Frozen model artifact changed")
    # Claim before exposing results. A crash requires documenting test exposure,
    # rather than quietly treating another run as an untouched test set.
    with (run/"TEST_RELEASED.json").open("x", encoding="utf-8") as stream:
        import json
        json.dump({"at": utc_now(), "protocol_sha256": saved_hash, "synthetic": synthetic}, stream)
    y = [r["label"] for r in rows]
    gold = ["blue" if r["baseline_gold_diff"] > 0 else "red" if r["baseline_gold_diff"] < 0 else "neither" for r in rows]
    results, predictions = {"gold_lead": metrics(y, gold)}, []
    selected_predictions = None
    for spec in protocol["models"]:
        model = joblib.load(run/f"{spec['id']}.joblib")  # Load only locally generated trusted artifacts.
        x = matrix(rows, spec["features"], np)
        probs = ordered_probabilities(model, x, np)
        pred = model.predict(x)
        results[spec["id"]] = metrics(y, pred, probs)
        if spec["id"] == protocol["selected_id"]:
            selected_predictions = pred
        for row, label, probabilities in zip(rows, pred, probs):
            predictions.append({"match_id": row["match_id"], "spawn_index": row["spawn_index"],
                                "model": spec["id"], "actual": row["label"], "predicted": str(label),
                                "probabilities": dict(zip(LABELS, probabilities.tolist()))})
    output = {"synthetic": synthetic, "protocol_sha256": saved_hash, "selected_id": protocol["selected_id"],
              "metrics": results, "predictions": predictions,
              "paired_bootstrap": paired_bootstrap(rows, selected_predictions, gold, replicates=replicates)}
    write_json(run/"test_results.json", output)
    return {"synthetic": synthetic, "selected_id": protocol["selected_id"],
            "primary_comparison": output["paired_bootstrap"]}


def predict_features(run, feature_rows, *, model_id=None):
    """Production inference accepts feature dictionaries only, never labels."""
    joblib, np, sklearn = dependencies()
    run = Path(run)
    protocol = read_json(run/"protocol.json")
    saved_hash = protocol.pop("protocol_sha256")
    if fingerprint(protocol) != saved_hash or protocol["environment"]["sklearn"] != sklearn.__version__:
        raise DataQualityError("Protocol changed or inference environment differs from training")
    chosen_id=model_id or protocol["selected_id"]
    spec = next((s for s in protocol["models"] if s["id"] == chosen_id),None)
    if spec is None:
        raise DataQualityError("Requested model is not in the saved run")
    if file_sha256(run/f"{spec['id']}.joblib") != spec["artifact_sha256"]:
        raise DataQualityError("Selected model artifact changed")
    x = np.asarray([[number_checked(r[c]) for c in spec["features"]] for r in feature_rows], dtype=float)
    model = joblib.load(run/f"{spec['id']}.joblib")
    probs = ordered_probabilities(model, x, np)
    return [{"prediction": str(label), "probabilities": dict(zip(LABELS, p.tolist())),
             "synthetic_model": protocol["synthetic"]} for label, p in zip(model.predict(x), probs)]


def number_checked(value):
    import math
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DataQualityError("Inference feature must be a finite number")
    return value
