"""Clearly synthetic timelines for software verification, NEVER project evidence."""

import copy
import random

from .io import write_json


def match_fixture(number=1, *, kills=None, duration_ms=1800000):
    """Modern Match-V5-shaped fixture with future-frame event containers."""
    if kills is None:
        kills = [(360000, 100), (720000, 200), (1200000, 100)]
    mid = f"NA1_{number}"
    rng = random.Random(number)
    roster = [{"participantId": pid, "teamId": 100 if pid <= 5 else 200,
               "championId": pid, "win": pid <= 5} for pid in range(1, 11)]
    match = {"_synthetic": True, "metadata": {"matchId": mid}, "info": {
        "queueId": 420, "mapId": 11, "gameVersion": "16.22.1.1",
        "gameStartTimestamp": 1794000000000 + number*3600000,
        "gameDuration": duration_ms/1000, "participants": roster}}
    timestamps = sorted(set(list(range(0, duration_ms+1, 60000))+[duration_ms]))
    frames = []
    advantage = rng.randint(-1200, 1200)
    for timestamp in timestamps:
        players = {}
        for pid in range(1, 11):
            players[str(pid)] = {"participantId": pid, "totalGold": max(0, 500+timestamp//150+(advantage if pid <= 5 else -advantage)),
                                 "xp": timestamp//100+pid*10,
                                 "position": {"x": rng.randint(1000, 13000), "y": rng.randint(1000, 13000)},
                                 "championStats": {"health": rng.choice([0, 800, 1200])}}
        frames.append({"timestamp": timestamp, "participantFrames": players, "events": []})
    for timestamp, team in kills:
        event = {"type": "ELITE_MONSTER_KILL", "monsterType": "DRAGON", "monsterSubType": "FIRE_DRAGON",
                 "timestamp": timestamp, "killerTeamId": team, "killerId": 1 if team == 100 else 6}
        next(f for f in frames if f["timestamp"] >= timestamp)["events"].append(event)
    return copy.deepcopy(match), {"_synthetic": True, "metadata": {"matchId": mid}, "info": {"frameInterval": 60000, "frames": frames}}


def write_smoke_fixtures(root, count=45):
    from pathlib import Path
    root = Path(root)
    for i in range(1, count+1):
        # Each game supplies blue, red, and delayed/neither opportunities.
        match, timeline = match_fixture(i)
        folder = root/"raw"/match["metadata"]["matchId"]
        write_json(folder/"match.json", match)
        write_json(folder/"timeline.json", timeline)
