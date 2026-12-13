"""Explicit spawn reconstruction and deterministic labels, independent of features."""

from dataclasses import dataclass
import math


class DataQualityError(ValueError):
    pass


ELEMENTAL = {"AIR_DRAGON", "EARTH_DRAGON", "FIRE_DRAGON", "WATER_DRAGON",
             "HEXTECH_DRAGON", "CHEMTECH_DRAGON"}
LABELS = ("blue", "red", "neither")


@dataclass(frozen=True)
class Rules:
    version: str
    first_spawn_ms: int
    respawn_ms: int
    soul_dragon_count: int
    horizon_ms: int
    max_snapshot_age_ms: int
    pit_x: float
    pit_y: float
    near_pit_radius: float
    allowed_patch_prefixes: list
    verified: bool
    verification_note: str

    def __post_init__(self):
        for name in ("first_spawn_ms", "respawn_ms", "soul_dragon_count", "horizon_ms", "max_snapshot_age_ms"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if any(not math.isfinite(getattr(self, name)) for name in ("pit_x", "pit_y", "near_pit_radius")) or self.near_pit_radius <= 0:
            raise ValueError("Pit geometry must be finite and radius positive")


def participant_teams(match):
    participants = match["info"]["participants"]
    teams = {int(p["participantId"]): int(p["teamId"]) for p in participants}
    if len(participants) != 10 or len(teams) != 10 or sorted(teams.values()) != [100]*5 + [200]*5:
        raise DataQualityError("Expected ten unique participants on two teams of five")
    return teams


def timeline_events(timeline):
    frames = timeline["info"]["frames"]
    if not frames or any("timestamp" not in f for f in frames):
        raise DataQualityError("Timeline has no timestamped frames")
    times = [f["timestamp"] for f in frames]
    if times != sorted(set(times)):
        raise DataQualityError("Frame timestamps must be unique and increasing")
    events = [e for frame in frames for e in frame.get("events", [])]
    if any("timestamp" not in e or e["timestamp"] < 0 for e in events):
        raise DataQualityError("Event has an invalid timestamp")
    return sorted(events, key=lambda e: e["timestamp"])


def credited_team(event, teams):
    explicit = event.get("killerTeamId")
    inferred = teams.get(event.get("killerId"))
    if explicit not in (None, 0, 100, 200):
        raise DataQualityError("Unknown objective team")
    if explicit in (100, 200) and inferred is not None and explicit != inferred:
        raise DataQualityError("Objective team disagrees with killer participant")
    team = explicit if explicit in (100, 200) else inferred
    if team not in (100, 200):
        raise DataQualityError("Cannot resolve objective acquisition team")
    return team


def annotate(match, timeline, rules, *, synthetic=False, review_only=False):
    """Return opportunity audit records, including exclusions (not just model rows).

    Full-horizon eligibility applies regardless of whether acquisition happens early.
    Unverified rules are allowed only on explicitly synthetic fixtures.
    """
    info = match["info"]
    match_id = match["metadata"]["matchId"]
    if timeline.get("metadata", {}).get("matchId") != match_id:
        raise DataQualityError("Match/timeline identity mismatch")
    if info.get("queueId") != 420 or info.get("mapId") != 11:
        raise DataQualityError("Only queue 420 / map 11 supported")
    if not synthetic:
        patch = ".".join(str(info["gameVersion"]).split(".")[:2])
        if (not rules.verified and not review_only) or not rules.verification_note.strip() or patch not in rules.allowed_patch_prefixes:
            raise DataQualityError("Rules require documented verification and an explicit allowed major.minor patch")
    teams = participant_teams(match)
    events = timeline_events(timeline)
    duration = float(info["gameDuration"]) * 1000
    if not math.isfinite(duration) or duration <= 0:
        raise DataQualityError("Invalid game duration (expected seconds for supported modern patches)")
    coverage = max([f["timestamp"] for f in timeline["info"]["frames"]] + [e["timestamp"] for e in events])
    end = min(duration, coverage)
    kills = [e for e in events if e.get("type") == "ELITE_MONSTER_KILL" and e.get("monsterType") == "DRAGON"]
    if len({e["timestamp"] for e in kills}) != len(kills):
        raise DataQualityError("Duplicate/ambiguous dragon kills")
    if any(e.get("monsterSubType") not in ELEMENTAL | {"ELDER_DRAGON"} for e in kills):
        raise DataQualityError("Unknown/missing dragon subtype; refusing to guess Elder status")
    spawn, index, cursor = rules.first_spawn_ms, 1, 0
    counts = {100: 0, 200: 0}
    rows = []
    while spawn <= duration:
        kill = kills[cursor] if cursor < len(kills) else None
        if kill is not None and (kill["timestamp"] < spawn or kill["timestamp"] > duration):
            raise DataQualityError("Dragon kill outside reconstructed lifetime; verify timing rules")
        if kill is not None and kill["monsterSubType"] == "ELDER_DRAGON":
            raise DataQualityError("Elder appeared before reconstructed soul; verify rules/data")
        team = credited_team(kill, teams) if kill else None
        horizon_end = spawn + rules.horizon_ms
        eligible = horizon_end <= end
        label = ("blue" if team == 100 else "red") if kill and kill["timestamp"] <= horizon_end else "neither"
        rows.append({"match_id": match_id, "spawn_index": index, "spawn_ms": spawn,
                     "horizon_end_ms": horizon_end, "label": label if eligible else None,
                     "eligible": eligible, "exclusion_reason": None if eligible else "incomplete_horizon",
                     "acquisition_ms": kill["timestamp"] if kill else None,
                     "acquisition_team": team, "rule_version": rules.version,
                     "review_only": review_only})
        if kill is None:
            break  # The same untaken dragon remains alive: no invented respawns.
        counts[team] += 1
        cursor += 1
        if counts[team] >= rules.soul_dragon_count:
            if any(e["monsterSubType"] != "ELDER_DRAGON" for e in kills[cursor:]):
                raise DataQualityError("Elemental dragon after soul transition")
            break
        spawn = kill["timestamp"] + rules.respawn_ms
        index += 1
    if cursor < len(kills) and not any(v >= rules.soul_dragon_count for v in counts.values()):
        raise DataQualityError("Unconsumed dragon kills after reconstruction")
    return rows
