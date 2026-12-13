"""Descriptive artifacts from already released test predictions; never refits."""

import csv
import json
from collections import Counter
from pathlib import Path

from .annotation import LABELS
from .final_protocol import DEFAULT, verify
from .io import read_json, write_json


def report(project, plan_path=DEFAULT):
    project=Path(project);plan=verify(project,plan_path);root=project/plan['test_root']
    result=read_json(root/'test-results-v1.json');dataset=read_json(root/'processed-v1.json')
    if result['plan_sha256']!=plan['plan_sha256'] or result['dataset_sha256']!=dataset['dataset_sha256']:
        raise ValueError('Released results do not belong to the frozen protocol/data')
    out=project/'results/prospective-final-v1'
    if out.exists():raise ValueError('Preserve prior analysis; choose a new version rather than overwriting')
    out.mkdir(parents=True)
    fitted=read_json(project/plan['active_at_freeze']['run']/'protocol.json')
    descriptions={m['id']:m['family']+' / '+m['feature_set'] for m in fitted['models']}
    descriptions['gold_lead']='Gold-lead rule'
    chosen={(p['match_id'],p['spawn_index']):p for p in result['predictions'] if p['model']==plan['selected_id']}
    rows=dataset['rows'];slices={}
    def add(name,batch):
        counts=Counter(r['label'] for r in batch)
        recalls={c:sum(chosen[r['match_id'],r['spawn_index']]['prediction']==c for r in batch if r['label']==c)/counts[c] if counts[c] else None for c in LABELS}
        slices[name]={'opportunities':len(batch),'matches':len({r['match_id'] for r in batch}),
                      'class_counts':dict(counts),'class_recall':recalls,
                      'balanced_accuracy':sum(recalls.values())/3 if all(x is not None for x in recalls.values()) else None}
    add('all',rows);add('first_dragon',[r for r in rows if r['spawn_index']==1]);add('later_dragons',[r for r in rows if r['spawn_index']>1])
    add('snapshot_under_30s',[r for r in rows if r['snapshot_age_ms']<30000]);add('snapshot_30_to_60s',[r for r in rows if r['snapshot_age_ms']>=30000])
    tiers={}
    receipts=root/'manifests/collection.jsonl'
    for line in receipts.read_text().splitlines():
        entry=json.loads(line)
        if entry.get('status') in ('cached','downloaded'):
            tiers.setdefault(entry['match_id'],set()).update(entry.get('source_seed_current_tiers',[]))
    for tier in sorted({t for values in tiers.values() for t in values}):
        add('sampling_tier_'+tier,[r for r in rows if tier in tiers.get(r['match_id'],set())])
    write_json(out/'descriptive-slices.json',{'slices':slices,'limitation':'Different class mix and overlapping sampling-tier tags; no historical lobby rank, causal comparison, or independent significance claim for slices.'})
    ordered=sorted(rows,key=lambda r:(r['game_start_ms'],r['match_id'],r['spawn_index']))
    examples=[]
    for correct in (True,False):
        r=next((r for r in ordered if (chosen[r['match_id'],r['spawn_index']]['prediction']==r['label'])==correct),None)
        if r:examples.append({'row':r,'prediction':chosen[r['match_id'],r['spawn_index']],'correct':correct})
    write_json(out/'review-examples.json',{'selection':'Earliest-played correct and incorrect selected-model example, if available','examples':examples})
    # Player-overlap is descriptive; do not claim the temporal split is player-disjoint.
    development=read_json(project/plan['active_at_freeze']['dataset'])
    def players(ids,base):
        result=set()
        for mid in ids:
            match=read_json(base/'raw'/mid/'match.json')
            result.update(p['puuid'] for p in match['info']['participants'])
        return result
    previous=players({r['match_id'] for r in development['rows']},project/'data')
    current=players({r['match_id'] for r in rows},root)
    overlap={'development_unique_players':len(previous),'test_unique_players':len(current),
             'shared_players':len(previous&current),'fraction_test_players_seen_in_development':len(previous&current)/len(current)}
    write_json(out/'player-overlap.json',overlap)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    records=list(result['metrics'].items());fig,ax=plt.subplots(figsize=(11,6))
    values=[m['balanced_accuracy']*100 for _,m in records]
    ax.barh([descriptions[mid].replace('_',' ') for mid,_ in records],values,
            color=['#15803d' if mid==plan['selected_id'] else '#64748b' for mid,_ in records]);ax.invert_yaxis()
    ax.set(xlim=(0,100),xlabel='Final-test balanced accuracy (%)',title=f"Frozen model comparison | {len({r['match_id'] for r in rows})} games, {len(rows)} dragon opportunities")
    for i,v in enumerate(values):ax.text(v+1,i,f'{v:.1f}%',va='center')
    fig.text(.5,.02,'Green: selected before test collection. No model was refitted or selected using these scores.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'model-comparison.png',dpi=160);plt.close(fig)
    score=result['metrics'][plan['selected_id']];cm=np.asarray(score['confusion_matrix'])
    fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax)
    ax.set(xticks=range(3),xticklabels=LABELS,yticks=range(3),yticklabels=LABELS,xlabel='Predicted',ylabel='Actual',title='Frozen selected model — final-test errors')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout();fig.savefig(out/'confusion-matrix.png',dpi=160);plt.close(fig)
    bins=[]
    for index in range(3,10):
        batch=[p for p in chosen.values() if min(9,int(max(p['probabilities'].values())*10))==index]
        if batch:bins.append({'lower':index/10,'n':len(batch),'mean_confidence':float(np.mean([max(p['probabilities'].values()) for p in batch])),
                              'fraction_correct':sum(p['prediction']==p['actual'] for p in batch)/len(batch)})
    write_json(out/'confidence-bins.json',{'bins':bins,'limitation':'Top-label descriptive reliability bins, not recalibration or proof of accurate probabilities in each class.'})
    summary={'scope':'prospective_final_test','plan_sha256':plan['plan_sha256'],
             'dataset_summary':dataset['summary'],'selected_description':descriptions[plan['selected_id']],
             'selected_metrics':score,'primary_comparison':result['primary_comparison'],
             'player_overlap':overlap,'models_refitted':False,'model_reselected':False,
             'human_review_completed':False,'independent_replay_verification':False}
    write_json(out/'summary.json',summary)
    return {'output':str(out),'test_matches':slices['all']['matches'],'test_opportunities':len(rows),
            'selected_balanced_accuracy':score['balanced_accuracy'],'primary_comparison':result['primary_comparison']}


if __name__=='__main__':print(report(Path.cwd()))
