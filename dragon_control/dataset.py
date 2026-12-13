"""Build audited rows from cached matches and freeze chronological match splits."""

from collections import Counter
from pathlib import Path

from .annotation import DataQualityError, Rules, annotate, timeline_events, participant_teams
from .features import extract_features
from .io import fingerprint, read_json, utc_now, write_json


def build(config, data_root, output, *, synthetic=False):
    if Path(output).exists():
        raise ValueError("Dataset output already exists; choose a new versioned path to preserve prior experiments")
    rules = Rules(**config["rules"])
    if not synthetic and not rules.verified:
        raise DataQualityError("Real-data build blocked: verify patch rules in config first")
    rows, audits, excluded = [], [], []
    outside_window=[]
    paths = sorted((Path(data_root)/"raw").glob("*/match.json"))
    if not paths:
        raise DataQualityError("No cached matches; collect data or run the explicitly synthetic smoke check")
    for path in paths:
        try:
            match = read_json(path)
            if bool(match.get("_synthetic", False)) != synthetic:
                raise DataQualityError("Raw fixture/real provenance does not match build mode")
            timeline = read_json(path.with_name("timeline.json"))
            match_id = match["metadata"]["matchId"]
            if match_id != path.parent.name:
                raise DataQualityError("Cache directory and match ID disagree")
            if match["info"].get("gameStartTimestamp", 0) <= 0:
                raise DataQualityError("Missing match play time")
            start_seconds=match["info"]["gameStartTimestamp"]/1000
            if ((config.get("start_time") is not None and start_seconds < config["start_time"])
                    or (config.get("end_time") is not None and start_seconds >= config["end_time"])):
                outside_window.append(match_id)
                continue
            if match_id in config.get('quarantined_matches', {}):
                raise DataQualityError('Quarantined: ' + config['quarantined_matches'][match_id])
            if config.get('require_roster_dragon_credit'):
                teams = participant_teams(match)
                for event in timeline_events(timeline):
                    if event.get('type') == 'ELITE_MONSTER_KILL' and event.get('monsterType') == 'DRAGON':
                        team = teams.get(event.get('killerId'))
                        if team not in (100, 200) or event.get('killerTeamId') not in (None, 0, team):
                            raise DataQualityError('Dragon credit cannot be independently confirmed from roster')
            opportunities = annotate(match, timeline, rules, synthetic=synthetic)
            source_hash = fingerprint({"match": match, "timeline": timeline})
            for audit in opportunities:
                audit = dict(audit)
                if audit["eligible"]:
                    try:
                        extracted = extract_features(match, timeline, spawn_ms=audit["spawn_ms"],
                                                     spawn_index=audit["spawn_index"], rules=rules,
                                                     groups=config["feature_groups"])
                        baseline = extract_features(match, timeline, spawn_ms=audit["spawn_ms"],
                                                    spawn_index=audit["spawn_index"], rules=rules,
                                                    groups=["economy"])
                        rows.append({"match_id": match_id, "spawn_index": audit["spawn_index"],
                                     "spawn_ms": audit["spawn_ms"], "label": audit["label"],
                                     "game_start_ms": match["info"]["gameStartTimestamp"],
                                     "patch": match["info"]["gameVersion"], "source_sha256": source_hash,
                                     "baseline_gold_diff": baseline["features"]["gold_diff"],
                                     **extracted})
                    except DataQualityError as error:
                        audit.update(eligible=False, exclusion_reason=str(error))
                audits.append(audit)
        except (ValueError, KeyError, TypeError, OSError) as error:
            # A malformed match must never leave partially accepted model rows.
            rows = [r for r in rows if r["match_id"] != path.parent.name]
            audits = [r for r in audits if r["match_id"] != path.parent.name]
            excluded.append({"match_id": path.parent.name, "reason": str(error)})
    schema = sorted(rows[0]["features"]) if rows else []
    if any(sorted(r["features"]) != schema for r in rows):
        raise DataQualityError("Feature schema changed across rows")
    payload = {"created_at": utc_now(), "synthetic": synthetic, "config": config,
               "feature_names": schema, "rows": rows, "opportunity_audit": audits,
               "excluded_matches": excluded,
               "outside_collection_window":outside_window,
               "summary": {"cached_matches": len(paths), "usable_matches": len({r['match_id'] for r in rows}),
                           "examples": len(rows), "class_counts": dict(Counter(r["label"] for r in rows)),
                           "excluded_matches": len(excluded),
                           "outside_collection_window":len(outside_window),
                           "excluded_opportunities": sum(not a["eligible"] for a in audits)}}
    payload["dataset_sha256"] = fingerprint({"config": config, "synthetic": synthetic, "rows": rows})
    write_json(output, payload)
    if not rows:
        raise DataQualityError(f"No usable rows; exclusion audit was written to {output}")
    return payload["summary"]


def freeze_splits(dataset, output, *, train_fraction=0.6, validation_fraction=0.2):
    if not dataset["synthetic"] and dataset["config"].get("data_role") in {"pilot_development", "development_expansion"}:
        raise DataQualityError("Inspected pilot data must use development-only splits; reserve new later matches for final testing")
    if Path(output).exists():
        raise ValueError("Split file already exists. Use a new versioned filename; do not overwrite frozen splits")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction+validation_fraction < 1):
        raise ValueError("Fractions must leave nonempty train, validation, and test cohorts")
    starts = {}
    for row in dataset["rows"]:
        mid, start = row["match_id"], row["game_start_ms"]
        if mid in starts and starts[mid] != start:
            raise DataQualityError("Match has inconsistent start time")
        starts[mid] = start
    ordered = sorted(starts, key=lambda mid: (starts[mid], mid))
    n = len(ordered)
    a, b = int(n*train_fraction), int(n*(train_fraction+validation_fraction))
    # Equal play-time batches must not straddle a temporal boundary.
    while 0 < a < n and starts[ordered[a-1]] == starts[ordered[a]]:
        a += 1
    b = max(b, a)
    while 0 < b < n and starts[ordered[b-1]] == starts[ordered[b]]:
        b += 1
    cohorts = {"train": ordered[:a], "validation": ordered[a:b], "test": ordered[b:]}
    if any(not cohort for cohort in cohorts.values()):
        raise DataQualityError("Too few distinct match-time batches for three chronological splits")
    result = {"dataset_sha256": dataset["dataset_sha256"], "synthetic": dataset["synthetic"],
              "created_at": utc_now(), "method": "chronological_match_disjoint", "cohorts": cohorts,
              "time_ranges": {name: [min(starts[m] for m in ids), max(starts[m] for m in ids)]
                              for name, ids in cohorts.items()}}
    result["split_sha256"] = fingerprint({"dataset": result["dataset_sha256"], "cohorts": cohorts})
    write_json(output, result)
    return result


def freeze_development_splits(dataset, output, *, train_fraction=0.75):
    """Pilot-only training/validation; never pretends an inspected pilot is final test data."""
    if Path(output).exists():
        raise ValueError("Split file already exists; choose a new versioned path")
    if not 0 < train_fraction < 1:
        raise ValueError("Development fraction must be between zero and one")
    starts={r["match_id"]:r["game_start_ms"] for r in dataset["rows"]}
    ordered=sorted(starts,key=lambda mid:(starts[mid],mid))
    cut=int(len(ordered)*train_fraction)
    while 0 < cut < len(ordered) and starts[ordered[cut-1]]==starts[ordered[cut]]:
        cut+=1
    cohorts={"train":ordered[:cut],"validation":ordered[cut:]}
    if any(not ids for ids in cohorts.values()):
        raise DataQualityError("Not enough distinct match times for development splits")
    result={"created_at":utc_now(),"scope":"development_only","dataset_sha256":dataset["dataset_sha256"],
            "synthetic":dataset["synthetic"],"cohorts":cohorts,
            "time_ranges":{name:[min(starts[mid] for mid in ids),max(starts[mid] for mid in ids)] for name,ids in cohorts.items()}}
    result["split_sha256"]=fingerprint({"dataset":dataset["dataset_sha256"],"cohorts":cohorts})
    write_json(output,result)
    return result
