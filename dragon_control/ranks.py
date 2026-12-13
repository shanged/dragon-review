"""Current public rank context, stored separately from prediction features.

Current ladder ranks are not historical match-time ranks or hidden MMR.
"""

from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.parse import quote

from .io import fingerprint,read_json,utc_now,write_json
from .riot import RiotClient


TIERS=("IRON","BRONZE","SILVER","GOLD","PLATINUM","EMERALD","DIAMOND")
DIVISIONS=("IV","III","II","I")
APEX=("MASTER","GRANDMASTER","CHALLENGER")


def rank_score(tier,division):
    if tier in TIERS and division in DIVISIONS:return TIERS.index(tier)*4+DIVISIONS.index(division)
    if tier in APEX:return 28+APEX.index(tier)
    raise ValueError("Unsupported rank tier/division; refusing to guess")


def rank_label(score):
    value=max(0,min(30,int(float(score)+.5)))
    if value>=28:return APEX[value-28].title()
    return f"{TIERS[value//4].title()} {DIVISIONS[value%4]}"


def summarize_ranks(match,snapshots):
    rows=[]
    for p in match["info"]["participants"]:
        snapshot=snapshots.get(p["puuid"])
        rank=snapshot.get("rank") if snapshot else None
        status='ranked' if rank else 'unranked' if snapshot and 'rank' in snapshot else 'not_looked_up'
        reason={'ranked':'Current solo/duo ladder entry','unranked':'Lookup returned no current solo/duo rank','not_looked_up':'No saved lookup for this player; use Look up current ranks'}[status]
        rows.append({"participant_id":p["participantId"],"champion":p.get("championName",str(p["participantId"])),
                     "team":p["teamId"],"rank":rank_label(rank["score"]) if rank else "Unranked" if status=='unranked' else "Not looked up",
                     "status":status,"reason":reason,
                     "score":rank["score"] if rank else None,"fetched_at":snapshot["fetched_at"] if snapshot else None})
    known=[r["score"] for r in rows if r["score"] is not None]
    complete=len(rows)==10 and len(known)==10
    return {"players":rows,"ranked_count":len(known),"complete":complete,
            "unranked_count":sum(r['status']=='unranked' for r in rows),
            "not_looked_up_count":sum(r['status']=='not_looked_up' for r in rows),
            "average_rank":rank_label(sum(known)/10) if complete else None,
            "basis":"Current solo/duo ranks; ordinal tier/division mean, LP ignored. Not historical rank or MMR.",
            "lookup_times":sorted({r["fetched_at"] for r in rows if r["fetched_at"]})}


def cached_rank_snapshots(match,cache):
    result={}
    for p in match["info"]["participants"]:
        path=Path(cache)/(fingerprint(p["puuid"])+".json")
        if path.exists():result[p["puuid"]]=read_json(path)
    return result


def fetch_current_ranks(match,cache,*,client=None):
    client=client or RiotClient()
    cache=Path(cache)
    snapshots=cached_rank_snapshots(match,cache)
    cutoff=datetime.now(timezone.utc)-timedelta(hours=24)
    for p in match["info"]["participants"]:
        puuid=p["puuid"];old=snapshots.get(puuid)
        if old and datetime.fromisoformat(old["fetched_at"])>=cutoff:continue
        entries=client.get("/lol/league/v4/entries/by-puuid/"+quote(puuid,safe=""),host="na1")
        if not isinstance(entries,list):raise ValueError("Unexpected league response")
        solo=[entry for entry in entries if entry.get("queueType")=="RANKED_SOLO_5x5"]
        if len(solo)>1:raise ValueError("Ambiguous current solo/duo rank")
        rank=None
        if solo:
            tier,division=solo[0]["tier"],solo[0]["rank"]
            rank={"tier":tier,"division":division,"score":rank_score(tier,division)}
        snapshot={"fetched_at":utc_now(),"basis":"current_solo_duo","rank":rank}
        write_json(cache/(fingerprint(puuid)+".json"),snapshot)
        snapshots[puuid]=snapshot
    return summarize_ranks(match,snapshots)
