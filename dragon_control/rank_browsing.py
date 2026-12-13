"""Offline browsing by documented seed rank; never an inferred lobby rank."""

import json
from pathlib import Path

from .io import read_json, fingerprint
from .ranks import TIERS, APEX

ORDER=TIERS+APEX
SORTS=('Newest first','Oldest first','Seed rank: low to high','Seed rank: high to low')


def load_seed_tiers(project, match_ids, *, receipt_path=None):
    project=Path(project);allowed=set(match_ids)
    tiers={mid:set() for mid in allowed};sources={}
    seed_paths=[project/'seeds.local.json']+list((project/'data/manifests').glob('*/seeds.local.json'))
    for path in seed_paths:
        if not path.exists():continue
        for seed in read_json(path):
            if seed.get('puuid') and seed.get('seed_current_tier') in ORDER:
                sources.setdefault(fingerprint(seed['puuid'])[:16],set()).add(seed['seed_current_tier'])
    path=Path(receipt_path) if receipt_path is not None else project/'data/manifests/collection.jsonl'
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            try:receipt=json.loads(line)
            except json.JSONDecodeError:continue  # Interrupted append cannot establish rank.
            mid=receipt.get('match_id')
            if mid not in allowed or receipt.get('status') not in ('downloaded','cached'):continue
            explicit={t for t in receipt.get('source_seed_current_tiers',[]) if t in ORDER}
            tiers[mid].update(explicit)
            if not explicit:
                # Ambiguous historical seed snapshots cannot establish a tier.
                for source in receipt.get('source_seed_hashes',[]):
                    if len(sources.get(source,()))==1:tiers[mid].update(sources[source])
    return {mid:tuple(sorted(values,key=ORDER.index)) for mid,values in tiers.items()}


def browse_matches(matches, starts, tiers, *, tier='All seed tiers', sort='Newest first'):
    if sort not in SORTS:raise ValueError('Unknown game sort')
    if tier not in ('All seed tiers','Unknown')+tuple(t.title() for t in ORDER):
        raise ValueError('Unknown rank filter')
    result=[m for m in matches if tier=='All seed tiers'
            or (not tiers.get(m) if tier=='Unknown' else tier.upper() in tiers.get(m,()))]
    if sort in ('Newest first','Oldest first'):
        return sorted(result,key=lambda m:(starts[m],m),reverse=sort=='Newest first')
    # Unknowns always follow known ranks. Mixed-source games sort by their lowest
    # sampled tier and remain visibly tagged with every source tier.
    descending=sort=='Seed rank: high to low'
    def key(mid):
        values=tiers.get(mid,())
        score=min(ORDER.index(t) for t in values) if values else 0
        return (not bool(values),-score if descending else score,-starts[mid],mid)
    return sorted(result,key=key)
