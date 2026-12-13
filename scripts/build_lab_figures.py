"""Create print-sized analysis figures and supplemental statistics; no fitting."""
from pathlib import Path
from collections import Counter
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dragon_control.io import read_json,write_json,file_sha256
from dragon_control.modeling import predict_features,verify_inputs,metrics

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/lab-study-v1'
A=read_json(OUT/'analysis.json')
plan=read_json(ROOT/'configs/final-evaluation-v2.json')
run=ROOT/plan['active_at_freeze']['run'];p=read_json(run/'protocol.json')
d=read_json(ROOT/plan['active_at_freeze']['dataset']);s=read_json(ROOT/'data/manifests/expanded-jungler-development-v1.json')
cohorts=verify_inputs(d,s);selected=next(m for m in p['models'] if m['id']==p['selected_id'])
test=read_json(ROOT/'data/holdout-december-v1/processed-v1.json')
res=read_json(ROOT/'data/holdout-december-v1/test-results-v1.json')
labels=['blue','red','neither'];names={'gold_lead':'Gold rule','model_00':'Majority','model_01':'KNN (27)','model_02':'KNN (42)','model_03':'Logistic (27)','model_04':'Logistic (42), selected','model_05':'Forest (27)','model_06':'Forest (42)','posthoc_stage_gold':'Stage + gold, post-hoc'}
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'font.family':'DejaVu Sans','savefig.dpi':240})
def save(fig,name):
    fig.tight_layout();fig.savefig(OUT/name,dpi=240,bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(6.5,3.8))
for i,(mid,stats) in enumerate(A['model_metrics'].items()):
    x=stats['balanced_accuracy'];v=x['estimate']*100;l,h=np.array(x['interval_95'])*100
    color='#b45309' if mid.startswith('posthoc') else '#14532d' if mid=='model_04' else '#475569'
    ax.errorbar(v,i,xerr=[[v-l],[h-v]],fmt='o',color=color,capsize=3)
ax.set(yticks=range(9),yticklabels=list(names.values()),xlim=(25,78),xlabel='Balanced accuracy (%)',title='Frozen candidates and an exploratory diagnostic')
ax.invert_yaxis();ax.grid(axis='x',alpha=.2);save(fig,'01-model-comparison.png')

fig,ax=plt.subplots(figsize=(6.5,2.8));slices=A['stage_and_freshness_slices']
data=[]
for stage in ('first','later'):
    q=slices[stage];data.append([q['metrics']['class_counts'].get(c,0) for c in labels]);data.append([q['predicted_counts'].get(c,0) for c in labels])
data=np.array(data);left=np.zeros(4)
for j,(c,color) in enumerate(zip(labels,['#2563eb','#dc2626','#64748b'])):
    width=data[:,j]/data.sum(axis=1)*100;ax.barh(range(4),width,left=left,color=color,label=c)
    for i,w in enumerate(width):
        if w>8:ax.text(left[i]+w/2,i,str(data[i,j]),ha='center',va='center',color='white',fontsize=9)
    left+=width
ax.set(yticks=range(4),yticklabels=['First: actual (138)','First: predicted','Later: actual (386)','Later: predicted'],xlabel='Share of opportunities (%)',xlim=(0,100),title='Game stage changes both outcomes and predictions')
ax.invert_yaxis();ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False);save(fig,'02-stage-pattern.png')

fig,ax=plt.subplots(figsize=(6.5,2.7))
vals=[100*A['class_contributions_to_selected_minus_gold_balanced_accuracy'][c] for c in labels]
vals.append(sum(vals));ax.barh(range(4),vals,color=['#64748b','#64748b','#15803d','#1e3a8a']);ax.axvline(0,color='black',lw=.7)
for i,v in enumerate(vals):ax.text(v+(.5 if v>=0 else -.5),i,f'{v:+.2f}',va='center',ha='left' if v>=0 else 'right')
ax.set(yticks=range(4),yticklabels=['Blue recall contribution','Red recall contribution','Neither recall contribution','Net difference'],xlabel='Percentage points of balanced-accuracy difference',xlim=(-7,34),title='Where the gain over the gold rule comes from');ax.invert_yaxis();save(fig,'03-gain-decomposition.png')

prob=A['probability_quality'];fig,axs=plt.subplots(2,1,figsize=(6.5,4),gridspec_kw={'height_ratios':[3,1]},sharex=True)
bins=prob['top_label_bins'];axs[0].plot([0,1],[0,1],'--',color='#64748b',label='Perfect agreement')
axs[0].plot([b['confidence'] for b in bins],[b['accuracy'] for b in bins],'o-',color='#1d4ed8',label='Observed test bins')
axs[0].set(ylabel='Observed correctness',ylim=(0,1),title='Top-label probability reliability');axs[0].legend(frameon=False,fontsize=9)
axs[1].bar([b['confidence'] for b in bins],[b['n'] for b in bins],width=.06,color='#94a3b8');axs[1].set(xlabel='Mean predicted confidence',ylabel='n',xlim=(.3,1));save(fig,'04-reliability.png')

summary={}
for name,rows in cohorts.items():
    z=predict_features(run,[r['features'] for r in rows]);summary[name]={'matches':len({r['match_id'] for r in rows}),'opportunities':len(rows),'classes':dict(Counter(r['label'] for r in rows)),'metrics':metrics([r['label'] for r in rows],[x['prediction'] for x in z]),'time_ms':[min(r['game_start_ms'] for r in rows),max(r['game_start_ms'] for r in rows)]}
summary['test']={'matches':len({r['match_id'] for r in test['rows']}),'opportunities':len(test['rows']),'classes':dict(Counter(r['label'] for r in test['rows'])),'metrics':res['metrics'][plan['selected_id']],'time_ms':[min(r['game_start_ms'] for r in test['rows']),max(r['game_start_ms'] for r in test['rows'])]}
constant=[c for c in selected['features'] if len({r['features'][c] for r in cohorts['train']})==1]
rank=read_json(ROOT/'results/prospective-final-v1/descriptive-slices.json')['slices']
rank_summary=[{'tier':tier,**rank.get('sampling_tier_'+tier,{'n':0})} for tier in ('IRON','BRONZE','SILVER','GOLD','PLATINUM','EMERALD','DIAMOND','MASTER','GRANDMASTER','CHALLENGER')]

# Fixed-model grouped permutation on validation, not the final test.
import joblib
model_file=run/(plan['selected_id']+'.joblib');assert file_sha256(model_file)==selected['artifact_sha256']
model=joblib.load(model_file);columns=selected['features'];rows=cohorts['validation']
X=np.array([[r['features'][c] for c in columns] for r in rows]);y=[r['label'] for r in rows]
base=metrics(y,model.predict(X))['balanced_accuracy'];groups={}
ownership=d['rows'][0]['feature_groups']
for group in sorted(set(ownership[c] for c in columns)):
    idx=[i for i,c in enumerate(columns) if ownership[c]==group];rng=np.random.default_rng(441);drops=[]
    for repeat in range(30):
        shuffled=X.copy();order=rng.permutation(len(X));shuffled[:,idx]=X[order][:,idx]
        drops.append(base-metrics(y,model.predict(shuffled))['balanced_accuracy'])
    groups[group]={'mean_drop':float(np.mean(drops)),'shuffle_sd':float(np.std(drops)),'columns':[columns[i] for i in idx]}
fig,ax=plt.subplots(figsize=(6.5,2.7));ordered=sorted(groups,key=lambda g:groups[g]['mean_drop'],reverse=True)
ax.barh(ordered,[groups[g]['mean_drop']*100 for g in ordered],xerr=[groups[g]['shuffle_sd']*100 for g in ordered],color='#475569',capsize=3);ax.axvline(0,color='black',lw=.7);ax.invert_yaxis()
ax.set(xlabel='Validation balanced-accuracy drop (percentage points)',title='Fixed-model reliance on feature groups');save(fig,'05-group-reliance.png')

# A separate, exploratory sensitivity analysis preserves coarse game stage.
# It is not conditional permutation inference and still breaks correlations.
time_column=columns.index('game_minutes')
bands=np.floor(X[:,time_column]/5).astype(int)
conditioned={}
for group in groups:
    idx=[i for i,c in enumerate(columns) if ownership[c]==group]
    rng=np.random.default_rng(441);drops=[]
    for repeat in range(30):
        shuffled=X.copy()
        for band in np.unique(bands):
            members=np.flatnonzero(bands==band)
            order=rng.permutation(members)
            shuffled[np.ix_(members,idx)]=X[np.ix_(order,idx)]
        drops.append(base-metrics(y,model.predict(shuffled))['balanced_accuracy'])
    conditioned[group]={'mean_drop':float(np.mean(drops)),'shuffle_sd':float(np.std(drops))}
write_json(OUT/'group-reliance-within-stage.json',{
    'groups':conditioned,'repeats':30,'seed':441,'strata':'five-minute game-time bands',
    'scope':'validation_only_exploratory',
    'limitation':'Still breaks correlations across groups; measures fixed-model sensitivity, not causal importance or the gain from adding a feature.'})
fig,ax=plt.subplots(figsize=(6.5,3.2))
ordered=sorted(groups,key=lambda g:groups[g]['mean_drop'],reverse=True)
locations=np.arange(len(ordered))
for offset,values,label,color in [(-.18,groups,'Unrestricted shuffle','#475569'),(.18,conditioned,'Within five-minute bands','#0f766e')]:
    ax.barh(locations+offset,[values[g]['mean_drop']*100 for g in ordered],height=.34,
            xerr=[values[g]['shuffle_sd']*100 for g in ordered],label=label,color=color,capsize=2)
ax.set(yticks=locations,yticklabels=ordered,xlabel='Validation balanced-accuracy drop (percentage points)',
       title='Feature reliance changes when coarse stage is preserved')
ax.invert_yaxis();ax.axvline(0,color='black',lw=.7);ax.legend(frameon=False,fontsize=9)
save(fig,'06-stage-conditioned-reliance.png')
chosen={(x['match_id'],x['spawn_index']):x for x in res['predictions'] if x['model']==plan['selected_id']}
cases=[];ordered=sorted(test['rows'],key=lambda r:(r['game_start_ms'],r['match_id'],r['spawn_index']))
for kind,predicate in [('first_no_capture',lambda r,p:r['spawn_index']==1 and r['label']=='neither'),('first_captured_but_predicted_neither',lambda r,p:r['spawn_index']==1 and r['label']!='neither' and p['prediction']=='neither'),('later_wrong_team',lambda r,p:r['spawn_index']>1 and r['label'] in ['blue','red'] and p['prediction'] in ['blue','red'] and r['label']!=p['prediction']),('later_missed_neither',lambda r,p:r['spawn_index']>1 and r['label']=='neither')]:
    r=next(r for r in ordered if predicate(r,chosen[r['match_id'],r['spawn_index']]))
    audit=next(a for a in test['opportunity_audit'] if a['match_id']==r['match_id'] and a['spawn_index']==r['spawn_index'])
    cases.append({'selection':kind,'row':r,'audit':audit,'prediction':chosen[r['match_id'],r['spawn_index']]})
supplement={'cohorts':summary,'constant_training_columns':constant,'sampling_rank_slices':rank_summary,
            'validation_grouped_permutation':groups,'permutation_repeats':30,'permutation_seed':441,
            'case_examples':cases,'models':p['models']}
write_json(OUT/'supplement.json',supplement)
print(json.dumps({'constant_columns':constant,'group_reliance':groups,'training_metrics':summary['train']['metrics'],'rank_counts':[{k:x.get(k) for k in ['tier','n','matches','opportunities']} for x in rank_summary]},indent=2))
