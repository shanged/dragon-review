"""Bounded training-only temporal CV, then one validation look for a challenger."""

from pathlib import Path
import platform

from .io import fingerprint, read_json, write_json, utc_now, file_sha256
from .modeling import dependencies, verify_inputs, require_classes, metrics, matrix, ordered_probabilities


def temporal_folds(rows):
    """Group whole matches and equal start-time batches in expanding folds."""
    starts={}
    for r in rows:
        if r['match_id'] in starts and starts[r['match_id']]!=r['game_start_ms']:
            raise ValueError('Inconsistent match start time')
        starts[r['match_id']]=r['game_start_ms']
    times=sorted(set(starts.values()))
    if len(times)<10:raise ValueError('Need at least ten distinct training time batches')
    cuts=[int(len(times)*fraction) for fraction in (.4,.6,.8,1.0)]
    folds=[]
    for left,right in zip(cuts,cuts[1:]):
        training=set(times[:left]);evaluation=set(times[left:right])
        a=[r for r in rows if r['game_start_ms'] in training]
        b=[r for r in rows if r['game_start_ms'] in evaluation]
        require_classes(a,'inner training');require_classes(b,'inner validation')
        folds.append((a,b))
    return folds


def fit_challenger(dataset,splits,columns,experiment,output,*,synthetic=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import ParameterGrid
    from threadpoolctl import threadpool_limits
    joblib,np,sklearn=dependencies()
    cohorts=verify_inputs(dataset,splits,synthetic=synthetic)
    require_classes(cohorts['validation'],'validation')
    output=Path(output)
    if output.exists():raise ValueError('Preserve previous challenger experiments; choose a new run')
    if not columns or set(columns)-set(dataset['feature_names']):raise ValueError('Unknown feature schema')
    folds=temporal_folds(cohorts['train'])
    output.mkdir(parents=True)
    manifest={'dataset_sha256':dataset['dataset_sha256'],'split_sha256':splits['split_sha256'],
              'synthetic':synthetic,'columns':columns,'experiment':experiment,
              'folds':[{'train_matches':sorted({r['match_id'] for r in a}),
                        'inner_validation_matches':sorted({r['match_id'] for r in b})} for a,b in folds]}
    write_json(output/'design-before-fit.json',manifest)
    seed=experiment['seed'];baseline_scores=[];candidates=[]
    with threadpool_limits(limits=2):
        for a,b in folds:
            model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=seed,**experiment['baseline_logistic']))
            model.fit(matrix(a,columns,np),[r['label'] for r in a])
            baseline_scores.append(metrics([r['label'] for r in b],model.predict(matrix(b,columns,np))))
        for params in ParameterGrid(experiment['grid']):
            scores=[]
            for a,b in folds:
                model=HistGradientBoostingClassifier(random_state=seed,early_stopping=False,**params)
                model.fit(matrix(a,columns,np),[r['label'] for r in a])
                scores.append(metrics([r['label'] for r in b],model.predict(matrix(b,columns,np))))
            record={'parameters':params,'fold_scores':scores,
                    'mean_balanced_accuracy':float(np.mean([s['balanced_accuracy'] for s in scores])),
                    'mean_macro_f1':float(np.mean([s['macro_f1'] for s in scores]))}
            candidates.append(record)
            print('Completed training-only CV candidate',len(candidates),flush=True)
        # No outer validation scores enter the settings-selection rule.
        best=max(candidates,key=lambda r:(r['mean_balanced_accuracy'],r['mean_macro_f1']))
        write_json(output/'training-cv-selection.json',{'candidates':candidates,'selected':best,
                     'baseline_fold_scores':baseline_scores,
                     'baseline_mean_balanced_accuracy':float(np.mean([s['balanced_accuracy'] for s in baseline_scores]))})
        model=HistGradientBoostingClassifier(random_state=seed,early_stopping=False,**best['parameters'])
        model.fit(matrix(cohorts['train'],columns,np),[r['label'] for r in cohorts['train']])
        x=matrix(cohorts['validation'],columns,np)
        score=metrics([r['label'] for r in cohorts['validation']],model.predict(x),ordered_probabilities(model,x,np))
    joblib.dump(model,output/'model_00.joblib')
    gold=['blue' if r['baseline_gold_diff']>0 else 'red' if r['baseline_gold_diff']<0 else 'neither' for r in cohorts['validation']]
    protocol={'created_at':utc_now(),'synthetic':synthetic,'scope':'development_only',
        'dataset_sha256':dataset['dataset_sha256'],'split_sha256':splits['split_sha256'],
        'experiment':experiment,'selected_id':'model_00',
        'selection_rule':'mean inner chronological-training-CV balanced accuracy, then macro F1; outer validation evaluated once',
        'models':[{'id':'model_00','family':'hist_gradient_boosting','feature_set':'accepted_42_inputs',
                   'features':columns,'parameters':best['parameters'],'validation':score,
                   'artifact_sha256':file_sha256(output/'model_00.joblib')}],
        'gold_validation':metrics([r['label'] for r in cohorts['validation']],gold),
        'search_results':candidates,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__},
        'limitations':'Development challenger only. Existing validation has informed prior project decisions. No final-test access, active-model switch, or final-protocol change.'}
    protocol['protocol_sha256']=fingerprint(protocol);write_json(output/'protocol.json',protocol)
    return {'candidate_count':len(candidates),'inner_folds':len(folds),'validation':score,
            'frozen_final_model_changed':False}


def main():
    active=read_json('configs/active-review.json')
    previous=read_json(Path(active['run'])/'protocol.json')
    spec=next(m for m in previous['models'] if m['id']==previous['selected_id'])
    result=fit_challenger(read_json(active['dataset']),read_json('data/manifests/expanded-jungler-development-v1.json'),
        spec['features'],read_json('configs/boosting-challenger-v1.json'),'artifacts/boosting-challenger-v1')
    print(result)


if __name__=='__main__':main()
