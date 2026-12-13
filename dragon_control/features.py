"""Composable feature groups. Labels and post-spawn events never enter this API.

Add a builder below and register it in GROUPS. Each builder receives only a
cutoff-limited View. No builder receives the complete raw match/timeline.
"""

from dataclasses import dataclass
import math
from types import MappingProxyType

from .annotation import DataQualityError, credited_team, participant_teams, timeline_events


@dataclass(frozen=True)
class View:
    spawn_ms: int
    spawn_index: int
    frame_ms: int
    players: dict
    teams: dict
    events: tuple
    pit_x: float
    pit_y: float
    radius: float
    smite_users: tuple = ()
    previous_players: dict | None = None
    previous_frame_ms: int | None = None


def number(value, field):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DataQualityError(f"Missing/nonfinite numeric field: {field}")
    return value


def economy(view):
    result = {}
    for name, key in (("gold", "totalGold"), ("xp", "xp")):
        totals = {team: sum(number(p.get(key), key) for pid, p in view.players.items() if view.teams[pid] == team)
                  for team in (100, 200)}
        result.update({f"blue_{name}": totals[100], f"red_{name}": totals[200],
                       f"{name}_diff": totals[100] - totals[200]})
        if name == "gold":
            result["relative_gold_diff"] = (totals[100] - totals[200]) / max(1, totals[100] + totals[200])
    return result


def context(view):
    counts = {name: {100: 0, 200: 0} for name in ("kills", "dragons", "towers")}
    for event in view.events:
        kind = event.get("type")
        if kind == "CHAMPION_KILL":
            team = view.teams.get(event.get("killerId"))
            if team in (100, 200):  # Executions are not credited as team kills here.
                counts["kills"][team] += 1
        elif kind == "ELITE_MONSTER_KILL" and event.get("monsterType") == "DRAGON":
            counts["dragons"][credited_team(event, view.teams)] += 1
        elif kind == "BUILDING_KILL" and event.get("buildingType") == "TOWER_BUILDING":
            destroyed_team = event.get("teamId")
            if destroyed_team not in (100, 200):
                raise DataQualityError("Unknown destroyed turret team")
            counts["towers"][300-destroyed_team] += 1
    result = {"game_minutes": view.spawn_ms/60000, "spawn_index": view.spawn_index}
    for name, values in counts.items():
        result.update({f"blue_prior_{name}": values[100], f"red_prior_{name}": values[200],
                       f"prior_{name}_diff": values[100]-values[200]})
    return result


def positioning(view):
    result = {}
    for team, side in ((100, "blue"), (200, "red")):
        distances = []
        for pid, player in view.players.items():
            if view.teams[pid] == team:
                pos = player.get("position", {})
                distances.append(math.hypot(number(pos.get("x"), "position.x") - view.pit_x,
                                            number(pos.get("y"), "position.y") - view.pit_y))
        distances.sort()
        result.update({f"{side}_min_pit_distance": distances[0],
                       f"{side}_mean_pit_distance": sum(distances)/len(distances),
                       f"{side}_nearest_two_mean": sum(distances[:2])/2,
                       f"{side}_near_pit_count": sum(d <= view.radius for d in distances)})
    for suffix in ("min_pit_distance", "mean_pit_distance", "nearest_two_mean", "near_pit_count"):
        result[f"{suffix}_diff"] = result[f"blue_{suffix}"] - result[f"red_{suffix}"]
    return result


def availability(view):
    result = {}
    for team, side in ((100, "blue"), (200, "red")):
        result[f"{side}_snapshot_alive"] = sum(number(p.get("championStats", {}).get("health"), "health") > 0
                                                for pid, p in view.players.items() if view.teams[pid] == team)
    result["snapshot_alive_diff"] = result["blue_snapshot_alive"] - result["red_snapshot_alive"]
    return result


def jungler(view):
    """Snapshot XP/level of the sole Smite-equipped player per side.

    Starting spell loadout identifies participants; never use post-game role
    inference, final champion level, CS-to-pet assumptions, or final quest state.
    Ambiguous/missing identities get explicit masks and zero placeholders.
    """
    result = {}
    identified = {}
    for team, side in ((100, 'blue'), (200, 'red')):
        candidates = [pid for pid in view.smite_users if view.teams[pid] == team]
        known = len(candidates) == 1
        identified[side] = known
        result[f'{side}_jungler_identified'] = int(known)
        player = view.players[candidates[0]] if known else None
        for suffix, field in (('xp', 'xp'), ('level', 'level')):
            value = number(player.get(field), f'jungler.{field}') if known else 0
            if value < 0 or (known and suffix == 'level' and (value < 1 or int(value) != value)):
                raise DataQualityError(f'Invalid jungler {field}')
            result[f'{side}_jungler_{suffix}'] = value
    both = all(identified.values())
    result['both_junglers_identified'] = int(both)
    for suffix in ('xp', 'level'):
        result[f'jungler_{suffix}_diff'] = (result[f'blue_jungler_{suffix}'] - result[f'red_jungler_{suffix}']) if both else 0
    return result


def jungle_setup(view):
    """Jungler availability at the existing snapshot, never live Smite readiness."""
    result = {}
    for team, side in ((100, 'blue'), (200, 'red')):
        ids = [pid for pid in view.smite_users if view.teams[pid] == team]
        known = len(ids) == 1
        result[f'{side}_jungle_setup_known'] = int(known)
        alive, fraction, distance = 0, 0.0, 0.0
        if known:
            player = view.players[ids[0]]
            stats = player.get('championStats', {})
            health = number(stats.get('health'), 'jungler.health')
            maximum = number(stats.get('healthMax'), 'jungler.healthMax')
            if health < 0 or maximum <= 0:
                raise DataQualityError('Invalid jungler snapshot health')
            alive = int(health > 0)
            fraction = min(1.0, health / maximum)
            pos = player.get('position', {})
            distance = math.hypot(number(pos.get('x'), 'jungler.position.x') - view.pit_x,
                                  number(pos.get('y'), 'jungler.position.y') - view.pit_y)
        result.update({f'{side}_jungler_alive': alive,
                       f'{side}_jungler_health_fraction': fraction,
                       f'{side}_jungler_pit_distance': distance})
    both = result['blue_jungle_setup_known'] and result['red_jungle_setup_known']
    for name in ('alive', 'health_fraction', 'pit_distance'):
        result[f'jungler_{name}_diff'] = (result[f'blue_jungler_{name}'] - result[f'red_jungler_{name}']) if both else 0
    return result


def approach(view):
    """Two-snapshot radial distance change; not a route, speed, or intent estimate.

    Positive reduction means closer to the pit. Compare only participants alive
    at both endpoints with no recorded death between them. Recalls/teleports and
    unobserved detours can still affect this coarse measurement.
    """
    previous = view.previous_players
    gap = view.frame_ms - view.previous_frame_ms if view.previous_frame_ms is not None else 0
    available = (previous is not None and set(previous) == set(view.teams) and 30000 <= gap <= 90000)
    result = {'approach_history_available': int(available),
              'approach_interval_seconds': gap / 1000 if available else 0}
    died = {e.get('victimId') for e in view.events if available and e.get('type') == 'CHAMPION_KILL'
            and view.previous_frame_ms < e['timestamp'] <= view.frame_ms}
    for team, side in ((100, 'blue'), (200, 'red')):
        reductions = {}
        if available:
            for pid, player in view.players.items():
                old = previous[pid]
                if view.teams[pid] != team or pid in died:
                    continue
                if (number(player.get('championStats', {}).get('health'), 'health') <= 0
                        or number(old.get('championStats', {}).get('health'), 'previous.health') <= 0):
                    continue
                def distance(p):
                    pos = p.get('position', {})
                    return math.hypot(number(pos.get('x'), 'position.x') - view.pit_x,
                                      number(pos.get('y'), 'position.y') - view.pit_y)
                reductions[pid] = (distance(old) - distance(player)) * 60000 / gap
        result[f'{side}_approach_player_count'] = len(reductions)
        result[f'{side}_mean_pit_distance_reduction_per_minute'] = sum(reductions.values()) / len(reductions) if reductions else 0
        ids = [pid for pid in view.smite_users if view.teams[pid] == team]
        known = len(ids) == 1 and ids[0] in reductions
        result[f'{side}_jungler_approach_known'] = int(known)
        result[f'{side}_jungler_pit_distance_reduction_per_minute'] = reductions[ids[0]] if known else 0
    result['team_pit_distance_reduction_diff'] = (result['blue_mean_pit_distance_reduction_per_minute'] - result['red_mean_pit_distance_reduction_per_minute']) if result['blue_approach_player_count'] and result['red_approach_player_count'] else 0
    result['jungler_pit_distance_reduction_diff'] = (result['blue_jungler_pit_distance_reduction_per_minute'] - result['red_jungler_pit_distance_reduction_per_minute']) if result['blue_jungler_approach_known'] and result['red_jungler_approach_known'] else 0
    return result


GROUPS = MappingProxyType({"economy": economy, "context": context,
                          "positioning": positioning, "availability": availability,
                          "jungler": jungler, "jungle_setup": jungle_setup,
                          "approach": approach})


def extract_features(match, timeline, *, spawn_ms, spawn_index, rules, groups):
    if not groups or len(set(groups)) != len(groups) or set(groups) - set(GROUPS):
        raise ValueError(f"Choose unique feature groups from {sorted(GROUPS)}")
    frames = [f for f in timeline["info"]["frames"] if f["timestamp"] <= spawn_ms]
    if not frames:
        raise DataQualityError("No frame at/before spawn")
    frame = max(frames, key=lambda f: f["timestamp"])
    age = spawn_ms - frame["timestamp"]
    if age > rules.max_snapshot_age_ms:
        raise DataQualityError("Pre-spawn snapshot too old")
    players = {int(pid): p for pid, p in frame.get("participantFrames", {}).items()}
    teams = participant_teams(match)
    if set(players) != set(teams):
        raise DataQualityError("Snapshot missing participants")
    # Limit events before calling group builders. Final stats and labels are absent.
    events = tuple(e for e in timeline_events(timeline) if e["timestamp"] < spawn_ms)
    smite_users = tuple(int(p['participantId']) for p in match['info']['participants']
                        if 11 in (p.get('summoner1Id'), p.get('summoner2Id')))
    earlier = [f for f in frames if f['timestamp'] < frame['timestamp']] if 'approach' in groups else []
    previous = max(earlier, key=lambda f: f['timestamp']) if earlier else None
    previous_players = {int(pid): p for pid, p in previous.get('participantFrames', {}).items()} if previous else None
    view = View(spawn_ms, spawn_index, frame["timestamp"], players, teams, events,
                rules.pit_x, rules.pit_y, rules.near_pit_radius, smite_users,
                previous_players, previous['timestamp'] if previous else None)
    features, ownership = {}, {}
    for group in groups:
        values = GROUPS[group](view)
        if set(features) & set(values):
            raise ValueError("Feature builders emitted duplicate names")
        for key, value in values.items():
            number(value, key)
            ownership[key] = group
        features.update(values)
    return {"features": features, "feature_groups": ownership, "snapshot_ms": frame["timestamp"],
            "snapshot_age_ms": age}
