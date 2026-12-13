"""Post-release lab analysis. Reads frozen results; never fits or selects models."""

import csv
import json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

from .annotation import LABELS
from .final_protocol import DEFAULT,verify
from .io import read_json,write_json,file_sha256,utc_now
from .modeling import metrics


def score_confusions(cm):
    cm=np.asarray(cm,dtype=float)
    diag=np.diagonal(cm,axis1=-2,axis2=-1)
    actual=cm.sum(axis=-1);predicted=cm.sum(axis=-2)
    recall=np.divide(diag,actual,out=np.full_like(diag,np.nan),where=actual>0)
    f1=np.divide(2*diag,actual+predicted,out=np.zeros_like(diag),where=(actual+predicted)>0)
    return {'balanced_accuracy':recall.mean(axis=-1),'macro_f1':f1.mean(axis=-1),
            'accuracy':diag.sum(axis=-1)/cm.sum(axis=(-2,-1)),'recall':recall}


def bootstrap_confusions(grouped,replicates=10000,seed=441008):
    """Paired group bootstrap with identical draws across every model."""
    rng=np.random.default_rng(seed);n=len(grouped)
    weights=rng.multinomial(n,np.full(n,1/n),size=replicates)
    cm=np.einsum('bg,gkij->bkij',weights,np.asarray(grouped),optimize=True)
    scores=score_confusions(cm)
    valid=np.all(cm[:,0].sum(axis=-1)>0,axis=-1)
    return {k:v[valid] for k,v in scores.items()},int((~valid).sum())


def components(matches,members):
    parent={m:m for m in matches}
    def find(m):
        while parent[m]!=m:parent[m]=parent[parent[m]];m=parent[m]
        return m
    owner={}
    for mid in matches:
        for member in members.get(mid,()):
            if member in owner:parent[find(mid)]=find(owner[member])
            else:owner[member]=mid
    groups=defaultdict(list)
    for mid in matches:groups[find(mid)].append(mid)
    return list(groups.values())


def interval(values,alpha=.05):
    return np.quantile(values,[alpha/2,1-alpha/2]).tolist()


def run(project,output):
    project,output=Path(project),Path(output)
    if output.exists():raise ValueError('Use a new versioned analysis directory')
    plan=verify(project,project/DEFAULT);root=project/plan['test_root']
    result=read_json(root/'test-results-v1.json');data=read_json(root/'processed-v1.json')
    if result['plan_sha256']!=plan['plan_sha256'] or result['dataset_sha256']!=data['dataset_sha256']:
        raise ValueError('Released results and data do not match the frozen plan')
    rows=sorted(data['rows'],key=lambda r:(r['game_start_ms'],r['match_id'],r['spawn_index']))
    protocol=read_json(project/plan['active_at_freeze']['run']/'protocol.json')
    model_ids=['gold_lead']+[s['id'] for s in protocol['models']]+['posthoc_stage_gold']
    selected=model_ids.index(plan['selected_id']);classes=list(LABELS)
    lookup={(p['model'],p['match_id'],p['spawn_index']):p for p in result['predictions']}
    predictions=[]
    for mid in model_ids:
        if mid=='gold_lead':p=['blue' if r['baseline_gold_diff']>0 else 'red' if r['baseline_gold_diff']<0 else 'neither' for r in rows]
        elif mid=='posthoc_stage_gold':p=['neither' if r['spawn_index']==1 else ('blue' if r['baseline_gold_diff']>0 else 'red' if r['baseline_gold_diff']<0 else 'neither') for r in rows]
        else:p=[lookup[mid,r['match_id'],r['spawn_index']]['prediction'] for r in rows]
        predictions.append(p)
    matches=sorted({r['match_id'] for r in rows});positions={m:i for i,m in enumerate(matches)}
    grouped=np.zeros((len(matches),len(model_ids),3,3),dtype=int)
    for i,row in enumerate(rows):
        for k,p in enumerate(predictions):grouped[positions[row['match_id']],k,classes.index(row['label']),classes.index(p[i])]+=1
    points=score_confusions(grouped.sum(axis=0));boot,invalid=bootstrap_confusions(grouped)
    summaries={}
    for k,mid in enumerate(model_ids):
        summaries[mid]={name:{'estimate':float(points[name][k]),'interval_95':interval(boot[name][:,k])} for name in ('balanced_accuracy','macro_f1','accuracy')}
    secondary=[]
    other=[i for i,m in enumerate(model_ids) if m.startswith('model_') and i!=selected]
    for i in other:
        differences=boot['balanced_accuracy'][:,selected]-boot['balanced_accuracy'][:,i]
        secondary.append({'comparison':plan['selected_id']+' minus '+model_ids[i],
             'difference':float(points['balanced_accuracy'][selected]-points['balanced_accuracy'][i]),
             'interval_95':interval(differences),'bonferroni_family_95_interval':interval(differences,.05/len(other))})
    diagnostic_diff=boot['balanced_accuracy'][:,selected]-boot['balanced_accuracy'][:,-1]
    diagnostic={'definition':'POST-HOC diagnostic only: predict neither for first dragon; apply frozen gold-lead rule to later dragons.',
        'conceived_after_test_exposure':True,'not_a_frozen_test_candidate':True,
        'selected_minus_diagnostic':float(points['balanced_accuracy'][selected]-points['balanced_accuracy'][-1]),
        'exploratory_interval_95':interval(diagnostic_diff)}
    slices={}
    def add_slice(name,indices):
        batch=[rows[i] for i in indices];y=[r['label'] for r in batch]
        if not batch:return
        scores=metrics(y,[predictions[selected][i] for i in indices])
        support=Counter(y)
        if len(support)<3:scores['balanced_accuracy']=None
        slices[name]={'n':len(batch),'matches':len({r['match_id'] for r in batch}),'metrics':scores,
                      'predicted_counts':dict(Counter(predictions[selected][i] for i in indices))}
    add_slice('first',[i for i,r in enumerate(rows) if r['spawn_index']==1])
    add_slice('later',[i for i,r in enumerate(rows) if r['spawn_index']>1])
    add_slice('actual_capture',[i for i,r in enumerate(rows) if r['label']!='neither'])
    for low,high in ((0,20),(20,40),(40,61)):
        add_slice(f'snapshot_{low}_{high}s',[i for i,r in enumerate(rows) if low*1000<=r['snapshot_age_ms']<high*1000])
    # Real-world dependence diagnostics use identifiers internally; none exported.
    members={};train_members=set();validation_members=set()
    dev=read_json(project/plan['active_at_freeze']['dataset'])
    split=read_json(project/'data/manifests/expanded-jungler-development-v1.json')
    for mid in set(r['match_id'] for r in dev['rows']):
        match=read_json(project/'data/raw'/mid/'match.json')
        target=train_members if mid in split['cohorts']['train'] else validation_members
        target.update(p['puuid'] for p in match['info']['participants'])
    for mid in matches:
        match=read_json(root/'raw'/mid/'match.json');members[mid]={p['puuid'] for p in match['info']['participants']}
    all_test=set().union(*members.values())
    connected=components(matches,members)
    dependence={'test_unique_players':len(all_test),'seen_in_training':len(all_test&train_members),
        'seen_in_validation':len(all_test&validation_members),'seen_in_development':len(all_test&(train_members|validation_members)),
        'matches_with_training_player':sum(bool(members[m]&train_members) for m in matches),
        'shared_player_components':len(connected),'largest_component_matches':max(map(len,connected)),
        'component_size_counts':dict(Counter(map(len,connected)))}
    if len(connected)>=10:
        merged=np.asarray([grouped[[positions[m] for m in group]].sum(axis=0) for group in connected])
        sensitivity,bad=bootstrap_confusions(merged,seed=441009)
        dependence['posthoc_component_bootstrap']={'unit':'connected component of test matches sharing any recorded player',
            'invalid_replicates':bad,'selected_minus_gold_interval':interval(sensitivity['balanced_accuracy'][:,selected]-sensitivity['balanced_accuracy'][:,0]),
            'selected_balanced_accuracy_interval':interval(sensitivity['balanced_accuracy'][:,selected]),
            'limitation':'Exploratory dependence sensitivity; a small number of unequal components does not ensure valid population inference.'}
    else:dependence['posthoc_component_bootstrap']={'not_computed':'Fewer than ten connected components; too little independent cluster support for a stable sensitivity interval.'}
    add_slice('no_training_player',[i for i,r in enumerate(rows) if not members[r['match_id']]&train_members])
    # Probability quality: fixed predictions, no calibration fitted.
    prob=np.asarray([[lookup[plan['selected_id'],r['match_id'],r['spawn_index']]['probabilities'][c] for c in classes] for r in rows])
    y=np.asarray([classes.index(r['label']) for r in rows]);onehot=np.eye(3)[y]
    reliability=[];per_class=[]
    for j,c in enumerate(classes):
        bins=[]
        for b in range(10):
            ids=np.where(np.minimum(9,(prob[:,j]*10).astype(int))==b)[0]
            if len(ids):bins.append({'lower':b/10,'n':len(ids),'mean_probability':float(prob[ids,j].mean()),'observed_frequency':float((y[ids]==j).mean())})
        per_class.append({'class':c,'bins':bins,'mean_probability':float(prob[:,j].mean()),
                         'observed_frequency':float((y==j).mean()),'brier':float(np.mean((prob[:,j]-onehot[:,j])**2))})
    confidence=prob.max(axis=1);correct=np.asarray(predictions[selected])==np.asarray([r['label'] for r in rows])
    for b in range(3,10):
        ids=np.where(np.minimum(9,(confidence*10).astype(int))==b)[0]
        if len(ids):reliability.append({'lower':b/10,'n':len(ids),'confidence':float(confidence[ids].mean()),'accuracy':float(correct[ids].mean())})
    probability={'multiclass_brier_sum':float(np.mean(((prob-onehot)**2).sum(axis=1))),
        'multiclass_brier_class_average':float(np.mean((prob-onehot)**2)),
        'top_label_ece_10_bins':sum(b['n']*abs(b['confidence']-b['accuracy']) for b in reliability)/len(rows),
        'top_label_bins':reliability,'classwise':per_class,
        'at_least_80_percent':{'n':int((confidence>=.8).sum()),'accuracy':float(correct[confidence>=.8].mean()),'mean_confidence':float(confidence[confidence>=.8].mean())}}
    # Explicitly decompose the primary difference by class recall.
    recalls=points['recall'];contributions={c:float((recalls[selected,j]-recalls[0,j])/3) for j,c in enumerate(classes)}
    audit=data['opportunity_audit']
    boundary={'eligible_capture_within_5s_of_deadline':sum(a['eligible'] and a['acquisition_ms'] is not None and abs(a['acquisition_ms']-a['horizon_end_ms'])<=5000 for a in audit),
              'eligible_capture_within_10s_of_deadline':sum(a['eligible'] and a['acquisition_ms'] is not None and abs(a['acquisition_ms']-a['horizon_end_ms'])<=10000 for a in audit)}
    report={'created_at':utc_now(),'analysis_scope':'Post-release descriptive and exploratory analyses; no refitting, reselection, or label changes.',
        'primary_predeclared':result['primary_comparison'],'bootstrap_secondary':{'replicates':10000,'seed':441008,'missing_class_replicates':invalid},
        'model_metrics':summaries,'secondary_comparisons_exploratory':secondary,'posthoc_stage_gold':diagnostic,
        'class_contributions_to_selected_minus_gold_balanced_accuracy':contributions,
        'stage_and_freshness_slices':slices,'dependence':dependence,'probability_quality':probability,
        'boundary_sensitivity_counts':boundary,
        'input_artifact_sha256':{str(p.relative_to(project)):file_sha256(p) for p in [project/DEFAULT,root/'test-results-v1.json',root/'processed-v1.json',project/plan['active_at_freeze']['run']/'protocol.json']}}
    output.mkdir(parents=True);write_json(output/'analysis.json',report)
    with (output/'model-estimates.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['model','balanced_accuracy','ci_low','ci_high','macro_f1','ordinary_accuracy','role'])
        for mid,s in summaries.items():w.writerow([mid,s['balanced_accuracy']['estimate'],*s['balanced_accuracy']['interval_95'],s['macro_f1']['estimate'],s['accuracy']['estimate'],'posthoc diagnostic' if mid=='posthoc_stage_gold' else 'frozen'])
    print(json.dumps({'posthoc_diagnostic':summaries['posthoc_stage_gold'],'diagnostic_comparison':diagnostic,'dependence':dependence,'probability_quality':{k:v for k,v in probability.items() if k not in ['classwise','top_label_bins']},'class_contributions':contributions},indent=2))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--output',type=Path,default=Path('results/lab-study-v1'))
    args=parser.parse_args()
    run(args.project,args.output)
