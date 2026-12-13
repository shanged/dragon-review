"""Independent raw-event consistency checks; never claim human/replay verification."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from .io import fingerprint, file_sha256, read_json, write_json, utc_now


def check_match(match, timeline, audits, rows, rules):
    """Recompute timing, labels and key inputs without the production annotator."""
    errors = []
    mid = match['metadata']['matchId']
    def require(condition, reason):
        if not condition: errors.append({'match_id':mid,'reason':reason})
    require(timeline['metadata']['matchId'] == mid, 'timeline identity mismatch')
    frames = timeline['info']['frames']
    events = sorted([e for f in frames for e in f.get('events',[])],key=lambda e:e['timestamp'])
    kills = [e for e in events if e.get('type')=='ELITE_MONSTER_KILL' and e.get('monsterType')=='DRAGON']
    elemental = [e for e in kills if e.get('monsterSubType')!='ELDER_DRAGON']
    roster = {p['participantId']:p['teamId'] for p in match['info']['participants']}
    end = min(match['info']['gameDuration']*1000,max([f['timestamp'] for f in frames]+[e['timestamp'] for e in events]))
    by_index = {r['spawn_index']:r for r in rows}
    require(len(by_index)==len(rows),'duplicate model row')
    require(len({a['spawn_index'] for a in audits})==len(audits),'duplicate audit row')
    source = fingerprint({'match':match,'timeline':timeline})
    for audit in audits:
        index = audit['spawn_index']
        if index>1 and len(elemental)<index-1:
            require(False,'spawn invented without preceding capture');continue
        spawn = rules['first_spawn_ms'] if index==1 else elemental[index-2]['timestamp']+rules['respawn_ms']
        deadline = spawn+rules['horizon_ms']
        require(audit['spawn_ms']==spawn and audit['horizon_end_ms']==deadline,'inferred spawn/window mismatch')
        counts=Counter(roster.get(e.get('killerId'),e.get('killerTeamId')) for e in elemental[:index-1])
        require(not any(v>=rules['soul_dragon_count'] for v in counts.values()),'elemental opportunity after soul')
        valid_frames=[f for f in frames if f['timestamp']<=spawn]
        if not valid_frames:
            require(False,'no pre-spawn frame');continue
        frame=max(valid_frames,key=lambda f:f['timestamp']);age=spawn-frame['timestamp']
        eligible=deadline<=end and age<=rules['max_snapshot_age_ms']
        require(audit['eligible']==eligible,'eligibility disagrees with complete-window/snapshot policy')
        if not eligible:
            require(index not in by_index,'excluded opportunity has model row');continue
        captures=[e for e in elemental if spawn<=e['timestamp']<=deadline]
        require(len(captures)<=1,'multiple captures inside one horizon')
        expected='neither'
        if captures:
            e=captures[0];team=roster.get(e.get('killerId'))
            require(team in (100,200) and e.get('killerTeamId') in (None,0,team),'unconfirmed team credit')
            expected={100:'blue',200:'red'}.get(team,'unknown')
        require(audit['label']==expected,'audit label disagrees with independent raw window')
        row=by_index.get(index)
        if row is None:
            require(False,'eligible opportunity missing model row');continue
        require(row['label']==expected,'model label mismatch')
        require(row['snapshot_ms']==frame['timestamp'] and row['snapshot_age_ms']==age,'snapshot timing mismatch')
        require(row['source_sha256']==source,'raw source hash changed')
        require(all(isinstance(v,(int,float)) and math.isfinite(v) for v in row['features'].values()),'invalid feature value')
        players=frame['participantFrames'];features=row['features']
        for team,side in ((100,'blue'),(200,'red')):
            ids=[p for p,t in roster.items() if t==team]
            for suffix,field in (('gold','totalGold'),('xp','xp')):
                total=sum(players[str(pid)][field] for pid in ids)
                require(features[side+'_'+suffix]==total,'team '+suffix+' mismatch')
            smite=[p['participantId'] for p in match['info']['participants'] if p['teamId']==team and 11 in (p.get('summoner1Id'),p.get('summoner2Id'))]
            require(features[side+'_jungler_identified']==int(len(smite)==1),'jungler identity mask mismatch')
            if len(smite)==1:
                for field in ('xp','level'):
                    require(features[side+'_jungler_'+field]==players[str(smite[0])][field],'jungler '+field+' mismatch')
        for suffix in ('gold','xp'):
            require(features[suffix+'_diff']==features['blue_'+suffix]-features['red_'+suffix],suffix+' difference mismatch')
        for suffix in ('xp','level'):
            if features['both_junglers_identified']:
                require(features['jungler_'+suffix+'_diff']==features['blue_jungler_'+suffix]-features['red_jungler_'+suffix],'jungler '+suffix+' difference mismatch')
    return errors


def run(dataset_path, data_root, output):
    output=Path(output)
    if output.exists():raise ValueError('Preserve previous evidence; choose a versioned output')
    dataset=read_json(dataset_path)
    if dataset['synthetic'] or dataset['config'].get('data_role') not in {'pilot_development','development_expansion'}:
        raise ValueError('Only real development data can generate this readiness evidence')
    actual=fingerprint({k:dataset[k] for k in ('config','synthetic','rows')})
    if actual!=dataset['dataset_sha256']:raise ValueError('Development dataset changed')
    audits=defaultdict(list);rows=defaultdict(list)
    for a in dataset['opportunity_audit']:audits[a['match_id']].append(a)
    for r in dataset['rows']:rows[r['match_id']].append(r)
    errors=[]
    for mid,batch in sorted(audits.items()):
        folder=Path(data_root)/'raw'/mid
        errors.extend(check_match(read_json(folder/'match.json'),read_json(folder/'timeline.json'),batch,rows[mid],dataset['config']['rules']))
    report={'created_at':utc_now(),'dataset_path':str(dataset_path),'dataset_sha256':actual,
            'dataset_file_sha256':file_sha256(dataset_path),'audit_source_sha256':file_sha256(Path(__file__)),
            'scope':'development_only','validation_mode':'automated_raw_event_crosscheck',
            'matches_checked':len(audits),'opportunities_checked':sum(map(len,audits.values())),
            'model_rows_checked':len(dataset['rows']),'errors':errors,'passed':not errors,
            'human_review_completed':False,'replay_verified':False,
            'checks':['independent spawn sequence and 120-second labels','snapshot cutoff/freshness',
                      'full-horizon exclusions','team credit','source integrity','finite values',
                      'team gold/XP and differences','Smite-user XP/level and differences'],
            'limitations':['Agreement validates consistency, not independently observed spawn times.',
                           'Patch-specific spawn timings remain inferred using documented rules.',
                           'No human/replay verification is claimed. Existing coverage traces are agent-reviewed.']}
    report['evidence_sha256']=fingerprint(report)
    write_json(output,report)
    return {k:report[k] for k in ['passed','matches_checked','opportunities_checked','model_rows_checked','human_review_completed']}


def verify_evidence(project, path, dataset_sha256):
    project=Path(project);report=read_json(project/path)
    unsigned=dict(report);signature=unsigned.pop('evidence_sha256')
    if fingerprint(unsigned)!=signature or not report.get('passed') or report.get('errors'):
        raise ValueError('Automated validation evidence is changed or has unresolved failures')
    if (report['dataset_sha256']!=dataset_sha256
            or file_sha256(project/report['dataset_path'])!=report['dataset_file_sha256']
            or file_sha256(Path(__file__))!=report['audit_source_sha256']):
        raise ValueError('Automated validation belongs to different data or checker code')
    return {'ready_for_final_evaluation':True,'mode':report['validation_mode'],
            'evidence_sha256':signature,'human_review_completed':False,
            'independent_replay_verification':False,'limitations':report['limitations']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='data/processed/expanded-16.23-jungler-v1.json')
    parser.add_argument('--data',default='data')
    parser.add_argument('--output',default='results/automated-development-validation-v1.json')
    args=parser.parse_args();print(run(args.dataset,args.data,args.output))
