"""Small Riot client with bounded retries, pacing, and raw-response receipts.

Never logs headers, response bodies on errors, Riot IDs, or credentials.
"""

import json
import math
import os
import re
import random
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .io import append_jsonl, fingerprint, read_json, utc_now, write_json


class RiotError(RuntimeError):
    pass


class AuthenticationError(RiotError):
    pass


class StorageLimit(RuntimeError):
    pass


class CollectionBudget:
    """Single-collector byte budget, including existing data and log headroom."""

    def __init__(self, root, limit):
        self.root = Path(root)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("max_data_bytes must be a positive integer")
        self.limit = limit
        self.used = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        self.reserve = min(10_000_000, limit // 10)

    def write(self, path, value):
        # Existing validated caches are immutable; avoid temporary duplicate copies.
        if path.exists():
            return
        size = len((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
        if self.used + size > self.limit - self.reserve:
            raise StorageLimit("Data storage budget reached; cached progress is preserved")
        write_json(path, value)
        self.used += size


def load_key():
    """Environment first, then one ignored local file; never execute file content."""
    if os.environ.get("RIOT_API_KEY"):
        return os.environ["RIOT_API_KEY"].strip()
    path = Path(__file__).resolve().parents[1]/".env.local"
    if not path.exists():
        return ""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(lines) != 1 or not lines[0].startswith("RIOT_API_KEY="):
        raise AuthenticationError(".env.local must contain only a RIOT_API_KEY assignment (plus optional comments)")
    return lines[0].split("=",1)[1].strip()


def match_id_checked(match_id):
    if not re.fullmatch(r"NA1_[0-9]+", match_id):
        raise ValueError("Expected an NA1 numeric match ID")
    return match_id


class RiotClient:
    def __init__(self, *, interval=1.3, attempts=5, timeout=30,
                 opener=urlopen, sleep=time.sleep, clock=time.monotonic, key=None):
        self.key = key if key is not None else load_key()
        if not self.key:
            raise AuthenticationError("Set RIOT_API_KEY locally before live collection; do not paste it into chat.")
        if not math.isfinite(interval) or interval < 0 or attempts < 1:
            raise ValueError("Invalid client pacing/retry configuration")
        self.interval, self.attempts, self.timeout = interval, attempts, timeout
        self.opener, self.sleep, self.clock = opener, sleep, clock
        self.next_request = 0.0

    def get(self, path, params=None, *, host="americas"):
        allowed = {"americas": ("/lol/match/v5/", "/riot/account/v1/"), "na1": ("/lol/league/v4/",)}
        if host not in allowed or not path.startswith(allowed[host]):
            raise ValueError("Unsupported API path")
        url = f"https://{host}.api.riotgames.com" + path
        if params:
            url += "?" + urlencode({k: v for k, v in params.items() if v is not None})
        for attempt in range(self.attempts):
            self.sleep(max(0, self.next_request - self.clock()))
            self.next_request = self.clock() + self.interval
            try:
                request = Request(url, headers={"X-Riot-Token": self.key,
                                               "User-Agent": "CS441-DragonControl-Research/0.1",
                                               "Accept": "application/json"})
                with self.opener(request, timeout=self.timeout) as response:
                    return json.load(response)
            except HTTPError as error:
                if error.code in (401, 403):
                    content_type = (error.headers.get("Content-Type", "") if error.headers else "").lower()
                    if "text/plain" in content_type or "text/html" in content_type:
                        raise RiotError(f"HTTP {error.code} access denial without a JSON API response; check network/request headers before replacing the key.") from None
                    raise AuthenticationError("Riot rejected credentials (401/403); renew/check the local key.") from None
                if error.code not in (429, 500, 502, 503, 504):
                    raise RiotError(f"Riot returned HTTP {error.code}; no response body logged.") from None
                delay = min(2 ** attempt, 30)
                if error.code == 429:
                    # Never retry early when Riot specifies a longer wait.
                    try:
                        delay = float(error.headers.get("Retry-After", "120"))
                        if not math.isfinite(delay) or delay < 0:
                            delay = 120
                    except (TypeError, ValueError):
                        delay = 120
                    if delay > 60:
                        raise RiotError(f"Riot rate limit: wait at least {math.ceil(delay)} seconds, then resume collection.") from None
                if attempt + 1 < self.attempts:
                    self.sleep(delay)
            except (URLError, TimeoutError, OSError):
                if attempt + 1 < self.attempts:
                    self.sleep(min(2 ** attempt, 30))
        raise RiotError("Riot request failed after bounded retries; cached progress is preserved.")

    def resolve(self, game_name, tag_line):
        return self.get("/riot/account/v1/accounts/by-riot-id/" +
                        quote(game_name, safe="") + "/" + quote(tag_line, safe=""))["puuid"]

    def history(self, puuid, *, start=0, count=100, start_time=None, end_time=None):
        return self.get(f"/lol/match/v5/matches/by-puuid/{quote(puuid, safe='')}/ids",
                        {"queue": 420, "type": "ranked", "start": start, "count": count,
                         "startTime": start_time, "endTime": end_time})


def collect(config, seeds, root, *, client=None):
    if (config["platform"], config["routing"], config["queue_id"], config["map_id"]) != ("na1", "americas", 420, 11):
        raise ValueError("This collector currently supports NA ranked solo/duo on Summoner's Rift only")
    if not seeds or any("REPLACE_" in str(seed) for seed in seeds):
        raise ValueError("Provide real seed Riot IDs in seeds.local.json; example values cannot be collected")
    target, per_seed = config["target_matches"], config["matches_per_seed"]
    if not isinstance(target, int) or not isinstance(per_seed, int) or min(target, per_seed) < 1:
        raise ValueError("Match targets must be positive integers")
    client = client or RiotClient(interval=config["minimum_request_interval_seconds"])
    root = Path(root)
    budget = CollectionBudget(root, config["max_data_bytes"]) if "max_data_bytes" in config else None
    save = budget.write if budget else write_json
    log = root / "manifests" / "collection.jsonl"
    histories = []
    for seed in seeds:
        puuid = seed.get("puuid") or client.resolve(seed["game_name"], seed["tag_line"])
        ids = []
        for offset in range(0, per_seed, 100):
            batch = client.history(puuid, start=offset, count=min(100, per_seed-offset),
                                   start_time=config.get("start_time"), end_time=config.get("end_time"))
            if not isinstance(batch, list):
                raise RiotError("Unexpected match-history response")
            ids.extend(batch)
            if len(batch) < min(100, per_seed-offset):
                break
        histories.append((fingerprint(puuid)[:16], ids))
    seed_tiers = {fingerprint(s['puuid'])[:16]: s.get('seed_current_tier') for s in seeds if s.get('puuid')}
    # Round robin across seeds avoids spending the entire budget on seed one.
    discovered = {}
    for rank in range(max((len(ids) for _, ids in histories), default=0)):
        for source, ids in histories:
            if rank < len(ids):
                match_id = match_id_checked(ids[rank])
                discovered.setdefault(match_id, set()).add(source)
    counts = {"discovered": len(discovered), "cached": 0, "downloaded": 0, "excluded": 0, "failed": 0}
    completed = 0
    stop_reason = "history_exhausted"
    for match_id, sources in discovered.items():
        if completed >= target:
            stop_reason = "target_reached"
            break
        receipt = {"match_id": match_id, "source_seed_hashes": sorted(sources), "at": utc_now(),
                   "source_seed_current_tiers": sorted({seed_tiers[s] for s in sources if seed_tiers.get(s)})}
        try:
            directory = root / "raw" / match_id
            detail_path, timeline_path = directory / "match.json", directory / "timeline.json"
            was_cached = detail_path.exists() and timeline_path.exists()
            detail = read_json(detail_path) if detail_path.exists() else client.get(f"/lol/match/v5/matches/{match_id}")
            if detail.get("metadata", {}).get("matchId") != match_id:
                raise ValueError("Match detail ID mismatch")
            save(detail_path, detail)
            info = detail["info"]
            if info.get("queueId") != 420 or info.get("mapId") != 11:
                counts["excluded"] += 1
                append_jsonl(log, {**receipt, "status": "excluded", "reason": "queue_or_map"})
                continue
            played=info.get("gameStartTimestamp",0)/1000
            if ((config.get("start_time") is not None and played < config["start_time"])
                    or (config.get("end_time") is not None and played >= config["end_time"])):
                counts["excluded"]+=1
                append_jsonl(log,{**receipt,"status":"excluded","reason":"outside_play_time_window"})
                continue
            timeline = read_json(timeline_path) if timeline_path.exists() else client.get(f"/lol/match/v5/matches/{match_id}/timeline")
            if timeline.get("metadata", {}).get("matchId") != match_id or not timeline.get("info", {}).get("frames"):
                raise ValueError("Missing/mismatched timeline")
            save(timeline_path, timeline)
            append_jsonl(log, {**receipt, "status": "cached" if was_cached else "downloaded",
                              "game_start_ms": info.get("gameStartTimestamp"), "patch": info.get("gameVersion"),
                              "match_sha256": fingerprint(detail), "timeline_sha256": fingerprint(timeline)})
            counts["cached" if was_cached else "downloaded"] += 1
            completed += 1
            if config.get("show_progress") and completed % 25 == 0:
                print(f"Collection: {completed}/{target} matches; {counts['downloaded']} newly downloaded", flush=True)
        except StorageLimit:
            stop_reason = "storage_budget_reached"
            break
        except AuthenticationError:
            raise
        except (RiotError, ValueError, KeyError, json.JSONDecodeError) as error:
            counts["failed"] += 1
            append_jsonl(log, {**receipt, "status": "failed", "reason": type(error).__name__})
            if isinstance(error, RiotError):
                # Avoid hammering the service after exhausted retries or a long rate limit.
                raise
    result = {**counts, "completed": completed, "target": target,
              "stop_reason": "target_reached" if completed >= target else stop_reason}
    write_json(root / "manifests" / "last_collection.json", result)
    return result


def sample_seeds(config, output, *, client=None):
    """Rank-stratified convenience sample of current public NA ladder entries.

    Tier describes the seed at sampling time, not every player's historical rank.
    Freeze the sample file so a resume does not silently change the population.
    """
    output = Path(output)
    if output.exists():
        raise ValueError("Seed sample already exists; reuse it or choose a new versioned filename")
    if config["platform"] != "na1":
        raise ValueError("Public seed sampling currently supports NA only")
    spec = config["seed_sampling"]
    elite = {"MASTER": "masterleagues", "GRANDMASTER": "grandmasterleagues", "CHALLENGER": "challengerleagues"}
    valid_tiers = {"IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND"} | set(elite)
    if not spec["tiers"] or len(set(spec["tiers"])) != len(spec["tiers"]) or set(spec["tiers"]) - valid_tiers:
        raise ValueError("Choose distinct supported ladder tiers")
    if spec["division"] not in {"I", "II", "III", "IV"} or spec["page"] < 1 or spec["per_tier"] < 1:
        raise ValueError("Invalid seed sampling settings")
    client = client or RiotClient(interval=config["minimum_request_interval_seconds"])
    rng, records, seen = random.Random(spec["random_seed"]), [], set()
    sampled_at = utc_now()
    for tier in spec["tiers"]:
        if tier in elite:
            ladder = client.get(f"/lol/league/v4/{elite[tier]}/by-queue/RANKED_SOLO_5x5", host="na1")
            entries = ladder.get('entries') if isinstance(ladder, dict) else None
            if isinstance(entries, list):
                entries = [{**e, 'queueType': 'RANKED_SOLO_5x5'} for e in entries]
        else:
            entries = client.get(f"/lol/league/v4/entries/RANKED_SOLO_5x5/{tier}/{spec['division']}",
                                 {"page": spec["page"]}, host="na1")
        if not isinstance(entries, list) or any(not entry.get("puuid") for entry in entries):
            raise RiotError("Ladder response lacks PUUIDs; inspect current API schema before sampling")
        eligible = {entry["puuid"] for entry in entries if entry.get("queueType") == "RANKED_SOLO_5x5"}
        eligible = sorted(eligible - seen)
        if len(eligible) < spec["per_tier"]:
            raise RiotError(f"Insufficient public ladder entries in {tier}; adjust the declared sample page/population")
        if spec.get("activity_start_time") is not None:
            rng.shuffle(eligible)
            chosen=[]
            for candidate in eligible[:spec.get("max_activity_checks_per_tier",30)]:
                recent=client.history(candidate,count=spec.get("minimum_recent_matches",3),
                                      start_time=spec["activity_start_time"],end_time=spec.get("activity_end_time"))
                if len(recent)>=spec.get("minimum_recent_matches",3):
                    chosen.append(candidate)
                if len(chosen)==spec["per_tier"]:
                    break
            if len(chosen)<spec["per_tier"]:
                raise RiotError(f"Not enough recently active {tier} accounts within the declared request budget; choose a new ladder page or broader declared window")
        else:
            chosen = rng.sample(eligible, spec["per_tier"])
        for puuid in chosen:
            records.append({"puuid": puuid, "seed_current_tier": tier,
                            "seed_current_division": None if tier in elite else spec["division"],
                            "sampling_page": None if tier in elite else spec["page"],
                            "sampled_at": sampled_at, "sampling_seed": spec["random_seed"]})
            if spec.get("activity_start_time") is not None:
                records[-1].update(activity_start_time=spec["activity_start_time"],activity_end_time=spec.get("activity_end_time"),
                                   minimum_recent_matches=spec.get("minimum_recent_matches",3))
        seen.update(chosen)
    write_json(output, records)
    return {"sampled_accounts": len(records), "tiers": spec["tiers"], "output": str(output),
            "limitation": "rank-stratified convenience sample; historical match ranks are not established"}
