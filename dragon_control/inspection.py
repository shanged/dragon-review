"""Pilot diagnostics before approving any spawn rules. Does not create labels."""

from collections import Counter
from pathlib import Path
from statistics import median

from .annotation import DataQualityError, credited_team, participant_teams, timeline_events
from .io import read_json, write_json


def inspect_cache(root, output):
    paths = sorted((Path(root)/"raw").glob("*/match.json"))
    if not paths:
        raise DataQualityError("No cached matches to inspect")
    patches, intervals, missing, kills, errors = Counter(), Counter(), Counter(), [], []
    modes = Counter()
    starts, durations, final_coverage = [], [], []
    for path in paths:
        try:
            match, timeline = read_json(path), read_json(path.with_name("timeline.json"))
            modes["synthetic" if match.get("_synthetic",False) else "real"] += 1
            teams = participant_teams(match)
            events = timeline_events(timeline)
            patches[match["info"]["gameVersion"]] += 1
            starts.append(match["info"]["gameStartTimestamp"])
            durations.append(match["info"]["gameDuration"])
            frames = timeline["info"]["frames"]
            final_coverage.append({"match_id":path.parent.name,
                                   "duration_seconds":match["info"]["gameDuration"],
                                   "last_frame_ms":frames[-1]["timestamp"],
                                   "game_end_events_ms":[e["timestamp"] for e in events if e.get("type")=="GAME_END"]})
            intervals.update(b["timestamp"]-a["timestamp"] for a,b in zip(frames,frames[1:]))
            for frame in frames:
                for player in frame.get("participantFrames",{}).values():
                    for name in ("totalGold", "xp", "position"):
                        missing[name] += int(name not in player)
                    missing["health"] += int("health" not in player.get("championStats",{}))
            for event in events:
                if event.get("type") == "ELITE_MONSTER_KILL" and event.get("monsterType") == "DRAGON":
                    kills.append({"match_id": match["metadata"]["matchId"], "timestamp": event["timestamp"],
                                  "team": credited_team(event,teams), "subtype": event.get("monsterSubType"),
                                  "position": event.get("position")})
        except (OSError,ValueError,KeyError,TypeError) as error:
            errors.append({"match_id":path.parent.name,"reason":str(error)})
    positions=[k["position"] for k in kills if k["position"] and "x" in k["position"] and "y" in k["position"]]
    summary={"cached_matches":len(paths), "patch_counts":dict(patches), "provenance_counts":dict(modes),
             "game_start_range_ms":[min(starts),max(starts)] if starts else None,
             "duration_seconds":{"min":min(durations),"median":median(durations),"max":max(durations)} if durations else None,
             "final_timeline_coverage":final_coverage,
             "dragon_subtype_counts":dict(Counter(k["subtype"] for k in kills)),
             "frame_interval_ms_counts":dict(intervals), "missing_player_field_occurrences":dict(missing),
             "dragon_events":kills,"invalid_matches":errors,
             "median_recorded_dragon_kill_position": {"x":median(p["x"] for p in positions), "y":median(p["y"] for p in positions)} if positions else None,
             "warning":"Diagnostics only. Kill positions need not equal the pit center. No spawn timings or patch rules have been approved by this inspection."}
    write_json(output,summary)
    return {"output":str(output), "cached_matches":len(paths), "patch_counts":dict(patches), "invalid_matches":len(errors)}


def export_audit(dataset, output):
    import csv
    path=Path(output)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Never overwrite a manually reviewed file.
    with path.open("x",newline="",encoding="utf-8") as stream:
        columns=["synthetic","match_id","spawn_index","spawn_ms","horizon_end_ms","acquisition_ms","acquisition_team",
                 "label","eligible","exclusion_reason","rule_version","manual_expected_label","reviewer_notes"]
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        writer.writerows({"synthetic":dataset["synthetic"],**row} for row in dataset["opportunity_audit"])
    return {"output":str(output),"rows":len(dataset["opportunity_audit"]),"manual_review_completed":False}
