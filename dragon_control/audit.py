"""Provisional annotation traces with an independent event-window cross-check.

Review output is deliberately NOT a training dataset. It never approves rules.
"""

from collections import Counter
import csv
from pathlib import Path

from .annotation import Rules, annotate
from .features import extract_features
from .io import fingerprint, read_json, utc_now, write_json


def prepare_review(config, data_root, output):
    output=Path(output)
    if output.exists():
        raise ValueError("Review directory already exists; preserve the old audit and use a new path")
    rules=Rules(**config["rules"])
    if not rules.allowed_patch_prefixes:
        raise ValueError("Declare an exact patch scope before reviewing real annotations")
    candidates, excluded, outside=[],[],[]
    scoped_matches,zero_opportunity_matches=0,[]
    for path in sorted((Path(data_root)/"raw").glob("*/match.json")):
        match=read_json(path)
        patch=".".join(match["info"]["gameVersion"].split(".")[:2])
        played = match['info'].get('gameStartTimestamp', 0) / 1000
        if (patch not in rules.allowed_patch_prefixes
                or (config.get('start_time') is not None and played < config['start_time'])
                or (config.get('end_time') is not None and played >= config['end_time'])):
            outside.append(path.parent.name)
            continue
        if match.get("_synthetic"):
            raise ValueError("Real pilot review cannot accept synthetic fixtures")
        scoped_matches+=1
        try:
            timeline=read_json(path.with_name("timeline.json"))
            annotated=annotate(match,timeline,rules,review_only=True)
            if not annotated:
                zero_opportunity_matches.append(path.parent.name)
            # Independent check: collect raw window events directly, resolve teams
            # through the roster, and count explicit soul events separately.
            roster={p["participantId"]:p["teamId"] for p in match["info"]["participants"]}
            events=[e for f in timeline["info"]["frames"] for e in f.get("events",[])]
            soul_events=[{"timestamp":e["timestamp"],"team":e.get("teamId")} for e in events if e.get("type")=="DRAGON_SOUL_GIVEN" and e.get("teamId") in (100,200)]
            uncredited=[e["timestamp"] for e in events if e.get("type")=="DRAGON_SOUL_GIVEN" and e.get("teamId") not in (100,200)]
            source_hash=fingerprint({"match":match,"timeline":timeline})
            for row in annotated:
                relevant=[e for e in events if e.get("type")=="ELITE_MONSTER_KILL" and e.get("monsterType")=="DRAGON"
                          and e.get("monsterSubType")!="ELDER_DRAGON" and row["spawn_ms"]<=e["timestamp"]<=row["horizon_end_ms"]]
                expected=None
                if row["eligible"]:
                    if len(relevant)>1:
                        raise ValueError("Multiple elemental captures in one horizon")
                    expected="neither"
                    if relevant:
                        event=relevant[0]
                        team=roster.get(event.get("killerId"))
                        if team not in (100,200) or (event.get("killerTeamId") in (100,200) and team!=event["killerTeamId"]):
                            raise ValueError("Independent team-credit check failed")
                        expected={100:"blue",200:"red"}[team]
                extracted=None
                feature_error=None
                try:
                    extracted=extract_features(match,timeline,spawn_ms=row["spawn_ms"],spawn_index=row["spawn_index"],rules=rules,groups=config["feature_groups"])
                except ValueError as error:
                    feature_error=str(error)
                entry={**row,"patch":patch,"source_sha256":source_hash,"independent_label":expected,
                       "labels_agree":expected==row["label"],"soul_events":soul_events,
                       "uncredited_soul_named_events_ms":uncredited,
                       "feature_error":feature_error,"snapshot_ms":extracted["snapshot_ms"] if extracted else None,
                       "snapshot_age_ms":extracted["snapshot_age_ms"] if extracted else None}
                candidates.append(entry)
        except (ValueError,KeyError,TypeError,OSError) as error:
            candidates=[r for r in candidates if r["match_id"]!=path.parent.name]
            excluded.append({"match_id":path.parent.name,"reason":str(error)})
    if not candidates:
        raise ValueError("No review opportunities in declared patch scope")
    # Audit sampling is intentionally stratified for coverage, not an evaluation sample.
    selected=[]
    for label in ("blue","red","neither"):
        selected.extend([r for r in candidates if r["eligible"] and r["label"]==label][:12])
    selected.extend([r for r in candidates if not r["eligible"]][:6])
    selected.extend([r for r in candidates if r["soul_events"] and r not in selected][:6])
    selected=selected[:50]
    summary={"matches_in_scope":scoped_matches,"matches_with_opportunities":len({r['match_id'] for r in candidates}),
             "zero_opportunity_matches":len(zero_opportunity_matches),"opportunities":len(candidates),
             "eligible_counts":dict(Counter(r["label"] for r in candidates if r["eligible"])),
             "incomplete_horizons":sum(not r["eligible"] for r in candidates),
             "independent_label_disagreements":sum(not r["labels_agree"] for r in candidates),
             "feature_errors":sum(r["feature_error"] is not None for r in candidates),
             "outside_patch_or_date_scope":len(outside),"rejected_matches":len(excluded),"selected_for_trace":len(selected)}
    payload={"created_at":utc_now(),"review_only":True,"rules_approved":False,"human_review_completed":False,
             "config":config,"summary":summary,"candidates":candidates,"selected_traces":selected,
             "excluded_matches":excluded,"outside_scope_match_ids":outside,
             "zero_opportunity_match_ids":zero_opportunity_matches,
             "limitation":"Agreement checks implementation consistency, not the truth of the shared spawn-timing assumptions."}
    write_json(output/"review.json",payload)
    with (output/"trace-review.csv").open("x",newline="",encoding="utf-8") as stream:
        fields=["match_id","patch","spawn_index","spawn_ms","snapshot_ms","snapshot_age_ms","horizon_end_ms",
                "acquisition_ms","acquisition_team","eligible","label","independent_label","labels_agree","feature_error",
                "human_expected_label","reviewer_notes"]
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(selected)
    return summary
