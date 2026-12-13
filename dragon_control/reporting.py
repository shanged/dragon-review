"""Turn released predictions into tables and descriptive review questions."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from .annotation import LABELS
from .io import read_json, write_json


def report(dataset, splits, run):
    run = Path(run)
    result = read_json(run/"test_results.json")
    protocol = read_json(run/"protocol.json")
    if result["protocol_sha256"] != protocol["protocol_sha256"] or protocol["dataset_sha256"] != dataset["dataset_sha256"] or protocol["split_sha256"] != splits["split_sha256"]:
        raise ValueError("Report inputs are from different runs")
    rows = dataset["rows"]
    cohorts = {name: set(ids) for name, ids in splits["cohorts"].items()}
    summary = {}
    for name, ids in cohorts.items():
        batch = [r for r in rows if r["match_id"] in ids]
        summary[name] = {"matches": len(ids), "opportunities": len(batch),
                         "classes": dict(Counter(r["label"] for r in batch)),
                         "patches": dict(Counter(r["patch"] for r in batch)),
                         "snapshot_age_ms": {"min": min(r["snapshot_age_ms"] for r in batch),
                                             "max": max(r["snapshot_age_ms"] for r in batch),
                                             "mean": sum(r["snapshot_age_ms"] for r in batch)/len(batch)}}
    write_json(run/"dataset_summary.json", summary)
    names = {m["id"]: f"{m['family']} / {m['feature_set']}" for m in protocol["models"]}
    names["gold_lead"] = "Gold-lead heuristic"
    with (run/"comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "description", "balanced_accuracy", "macro_f1", "accuracy", "log_loss", "synthetic"])
        for mid, value in result["metrics"].items():
            writer.writerow([mid, names[mid], value["balanced_accuracy"], value["macro_f1"], value["accuracy"], value.get("log_loss", ""), result["synthetic"]])
    chosen = [p for p in result["predictions"] if p["model"] == result["selected_id"]]
    predictions = {(p["match_id"], p["spawn_index"]): p for p in chosen}
    slices = defaultdict(list)
    for row in rows:
        if row["match_id"] not in cohorts["test"]:
            continue
        p = predictions[row["match_id"], row["spawn_index"]]
        gold = row["baseline_gold_diff"]
        slices["all"].append((row, p))
        slices["first_spawn" if row["spawn_index"] == 1 else "later_spawn"].append((row, p))
        slices["snapshot_age_0_30s" if row["snapshot_age_ms"] <= 30000 else "snapshot_age_30_60s"].append((row, p))
        slices["gold_gap_under_1000" if abs(gold) < 1000 else "gold_gap_at_least_1000"].append((row, p))
    slice_results = {}
    for name, batch in slices.items():
        support = Counter(r["label"] for r, _ in batch)
        recalls = {c: sum(p["predicted"] == c for r, p in batch if r["label"] == c)/support[c] if support[c] else None for c in LABELS}
        slice_results[name] = {"n": len(batch), "matches": len({r['match_id'] for r, _ in batch}),
                               "class_counts": dict(support), "recall": recalls,
                               "balanced_accuracy": sum(recalls.values())/3 if all(v is not None for v in recalls.values()) else None}
    write_json(run/"slice_analysis.json", slice_results)
    title = "SYNTHETIC SOFTWARE CHECK - NOT PROJECT FINDINGS" if result["synthetic"] else "Held-out dragon-control results"
    lines = [f"# {title}", "", "This file is generated from saved predictions. It is not a slide or video script.", "",
             "## Model comparison", "", "| Approach | Balanced accuracy | Macro F1 |", "|---|---:|---:|"]
    for mid, value in result["metrics"].items():
        lines.append(f"| {names[mid]} | {value['balanced_accuracy']:.3f} | {value['macro_f1']:.3f} |")
    bootstrap = result["paired_bootstrap"]
    lines += ["", f"Validation-selected model: `{result['selected_id']}`.", "",
              f"Selected minus gold-lead balanced accuracy: {bootstrap['difference']:.3f}; 95% match-bootstrap interval: {bootstrap['interval_95']}. {bootstrap['interpretation']}.",
              "", "## Descriptive review slices", "", "| Slice | Opportunities | Matches | Balanced accuracy |", "|---|---:|---:|---:|"]
    for name, value in slice_results.items():
        ba = "insufficient class coverage" if value["balanced_accuracy"] is None else f"{value['balanced_accuracy']:.3f}"
        lines.append(f"| {name} | {value['n']} | {value['matches']} | {ba} |")
    # Deterministic examples, rather than quietly cherry-picking only successes.
    ordered = sorted(chosen, key=lambda p: (p["match_id"], p["spawn_index"]))
    examples = []
    for correct in (True, False):
        candidate = next((p for p in ordered if (p["actual"] == p["predicted"]) == correct), None)
        if candidate:
            examples.append(candidate)
    write_json(run/"review_examples.json", {"selection": "first match-ID/spawn ordered correct and incorrect example, if available", "synthetic": result["synthetic"], "examples": examples})
    lines += ["", "## Interpretation work still required", "",
              "- Compare economy/context and setup models to determine whether positioning adds held-out value.",
              "- Use actual per-class support and intervals to qualify claims; small slices are exploratory.",
              "- Review failure examples against raw timelines and snapshot age.",
              "- Neither feature importance nor a predicted probability establishes which action would have caused a better outcome.",
              "- Do not present synthetic smoke outputs as real match evidence."]
    (run/"analysis.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"analysis": str(run/"analysis.md"), "synthetic": result["synthetic"]}
