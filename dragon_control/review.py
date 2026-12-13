"""Read-only data access and comparison helpers for the desktop viewer."""

from datetime import datetime,timezone
from pathlib import Path

from .io import fingerprint,read_json,file_sha256
from .modeling import predict_features


METRICS={
    "Jungler distance to pit":("blue_jungler_pit_distance","red_jungler_pit_distance","jungler_pit_distance_diff","Straight-line map units at snapshot"),
    "Jungler alive":("blue_jungler_alive","red_jungler_alive","jungler_alive_diff","Alive at snapshot (1=yes, 0=no)"),
    "Jungler health fraction":("blue_jungler_health_fraction","red_jungler_health_fraction","jungler_health_fraction_diff","Fraction of maximum health at snapshot"),
    "Team distance reduction":("blue_mean_pit_distance_reduction_per_minute","red_mean_pit_distance_reduction_per_minute","team_pit_distance_reduction_diff","Map units/minute closer to pit (two snapshots; not travel speed)"),
    "Jungler distance reduction":("blue_jungler_pit_distance_reduction_per_minute","red_jungler_pit_distance_reduction_per_minute","jungler_pit_distance_reduction_diff","Map units/minute closer to pit (two snapshots; not travel speed)"),
    "Jungler experience":("blue_jungler_xp","red_jungler_xp","jungler_xp_diff","XP at snapshot (sole Smite user)"),
    "Jungler level":("blue_jungler_level","red_jungler_level","jungler_level_diff","Level at snapshot (sole Smite user)"),
    "Team gold":("blue_gold","red_gold","gold_diff","Gold"),
    "Team experience":("blue_xp","red_xp","xp_diff","XP"),
    "Prior kills":("blue_prior_kills","red_prior_kills","prior_kills_diff","Kills"),
    "Prior dragons":("blue_prior_dragons","red_prior_dragons","prior_dragons_diff","Dragons"),
    "Prior towers":("blue_prior_towers","red_prior_towers","prior_towers_diff","Towers"),
    "Living players":("blue_snapshot_alive","red_snapshot_alive","snapshot_alive_diff","Players at snapshot"),
    "Closest player to pit":("blue_min_pit_distance","red_min_pit_distance","min_pit_distance_diff","Straight-line map units"),
    "Players near pit":("blue_near_pit_count","red_near_pit_count","near_pit_count_diff","Players within configured radius"),
}

INTEGER_METRICS={'Jungler alive','Jungler experience','Jungler level','Team gold','Team experience',
                 'Prior kills','Prior dragons','Prior towers','Living players','Players near pit'}


def format_number(value,decimals=1):
    """Readable quantities: grouping commas, useful precision, no trailing .0."""
    text=f'{value:,.{decimals}f}'
    if decimals:text=text.rstrip('0').rstrip('.')
    return '0' if text=='-0' else text


def metric_series(row,selected):
    selected=set(selected)
    def measured(name):
        f=row['features']
        if name=='team_pit_distance_reduction_diff':
            return bool(f.get('blue_approach_player_count') and f.get('red_approach_player_count'))
        if name=='jungler_pit_distance_reduction_diff':
            return bool(f.get('blue_jungler_approach_known') and f.get('red_jungler_approach_known'))
        if name.startswith(('blue_','red_')):
            side=name.split('_')[0]
            if name.endswith('_jungler_pit_distance_reduction_per_minute'):
                return bool(f.get(side+'_jungler_approach_known'))
            if name.endswith('_mean_pit_distance_reduction_per_minute'):
                return bool(f.get(side+'_approach_player_count'))
            if name in {side+'_jungler_'+s for s in ('alive','health_fraction','pit_distance')}:
                return bool(f.get(side+'_jungle_setup_known'))
            if '_jungler_' in name:
                return bool(f.get(side+'_jungler_identified'))
        if name.startswith('jungler_'):
            return bool(f.get('both_junglers_identified'))
        return True
    result={}
    for title,(blue,red,difference,unit) in METRICS.items():
        values=[(side,row["features"][name]) for side,name in (("Blue",blue),("Red",red))
                if name in selected and name in row["features"]
                and measured(name)]
        if not values and difference in selected and difference in row["features"]:
            if measured(difference):
                values=[("Blue minus red",row["features"][difference])]
        if values:result[title]={"unit":unit,"values":values,'integer':title in INTEGER_METRICS,
                                 'percentage':title=='Jungler health fraction'}
    return result


def clock_time(ms):
    minutes,seconds=divmod(int(ms)//1000,60)
    return f"{minutes}:{seconds:02d}"


def saved_final_results(project,run,protocol):
    """Read released scores only when they are bound to this exact saved run."""
    project,run=Path(project),Path(run)
    try:
        plan=read_json(project/'configs/final-evaluation-v2.json')
        unsigned=dict(plan);signature=unsigned.pop('plan_sha256')
        if fingerprint(unsigned)!=signature:return {}
        if (project/plan['active_at_freeze']['run']).resolve()!=run.resolve():return {}
        binding=next(value for name,value in plan['bindings'].items()
                     if (project/name.replace('\\','/')).resolve()==(run/'protocol.json').resolve())
        if file_sha256(run/'protocol.json')!=binding:return {}
        result=read_json(project/plan['test_root']/'test-results-v1.json')
        marker=read_json(project/plan['test_root']/'TEST_RELEASED.json')
        if result['plan_sha256']!=signature or marker['plan_sha256']!=signature:return {}
        if result['scope']!='prospective_final_test' or result['models_refitted'] is not False:return {}
        if result['selected_id']!=protocol['selected_id'] or plan['selected_id']!=protocol['selected_id']:return {}
        selected=[p for p in result['predictions'] if p['model']==protocol['selected_id']]
        if len(selected)!=result['metrics'][protocol['selected_id']]['n']:return {}
        return {'metrics':result['metrics'],'matches':len({p['match_id'] for p in selected}),
                'opportunities':len(selected),'test_root':str(project/plan['test_root']),
                'dataset_sha256':result.get('dataset_sha256'),'predictions':result['predictions']}
    except (OSError,ValueError,KeyError,TypeError,StopIteration):
        return {}


class ReviewStore:
    def __init__(self,project,dataset=None,run=None):
        self.project=Path(project)
        active = self.project/'configs/active-review.json'
        if dataset is None and run is None and active.exists():
            selected = read_json(active)
            dataset = self.project/selected['dataset']
            run = self.project/selected['run']
        self.dataset_path=Path(dataset) if dataset else self.project/"data/processed/pilot-16.22-v1.json"
        self.run=Path(run) if run else self.project/"artifacts/pilot-development-v1"
        self.data=read_json(self.dataset_path)
        self.protocol=read_json(self.run/"protocol.json")
        actual=fingerprint({"config":self.data["config"],"synthetic":self.data["synthetic"],"rows":self.data["rows"]})
        protocol_copy=dict(self.protocol); saved=protocol_copy.pop("protocol_sha256")
        if actual!=self.data["dataset_sha256"] or self.protocol["dataset_sha256"]!=actual or fingerprint(protocol_copy)!=saved:
            raise ValueError("Dataset or model protocol changed; choose matching saved artifacts")
        if self.data["synthetic"]!=self.protocol["synthetic"]:
            raise ValueError("Mixed synthetic and real artifacts")
        self.rows={(r["match_id"],r["spawn_index"]):r for r in self.data["rows"]}
        if len(self.rows)!=len(self.data["rows"]):raise ValueError("Duplicate opportunities")
        self.audits={}
        for a in self.data["opportunity_audit"]:self.audits.setdefault(a["match_id"],[]).append(a)
        starts={r["match_id"]:r["game_start_ms"] for r in self.data["rows"]}
        # Excluded-only games have no model row or prediction to inspect.
        self.matches=sorted(starts,key=lambda m:(starts[m],m),reverse=True)
        self.starts=starts
        from .rank_browsing import load_seed_tiers
        self.seed_tiers=load_seed_tiers(self.project,self.matches)
        self.ownership=dict(self.data["rows"][0]["feature_groups"])
        self.models={s["id"]:s for s in self.protocol["models"]}
        self.final_results=saved_final_results(self.project,self.run,self.protocol)
        self._predictions={};self._raw={};self._explanations={};self._loaded_models={}
        self._final_predictions={};self.final_match_ids=set();self.final_games_error=''
        self.cohorts={}
        # Only use a matching manifest, so training examples aren't presented as validation.
        for path in (self.project/"data/manifests").glob("*.json"):
            try:split=read_json(path)
            except (ValueError,OSError):continue
            if split.get("split_sha256")==self.protocol["split_sha256"]:
                self.cohorts={mid:name for name,ids in split["cohorts"].items() for mid in ids}
                break
        self._attach_final_games()

    def _attach_final_games(self):
        """Join released examples in memory; never score or modify the test cohort."""
        if not self.final_results:return
        root=Path(self.final_results['test_root']);path=root/'processed-v1.json'
        if not path.exists():
            self.final_games_error='Final-test game cache is not included.';return
        data=read_json(path)
        actual=fingerprint({k:data[k] for k in ('config','synthetic','rows')})
        if actual!=data['dataset_sha256'] or actual!=self.final_results['dataset_sha256']:
            raise ValueError('Final-test game cache does not match the released results')
        if data['synthetic'] or data['config']['rules']!=self.data['config']['rules']:
            raise ValueError('Final-test games use a different annotation protocol')
        rows={(r['match_id'],r['spawn_index']):r for r in data['rows']}
        matches={mid for mid,index in rows}
        if len(rows)!=len(data['rows']) or len(rows)!=self.final_results['opportunities']:
            raise ValueError('Incomplete or duplicated final-test examples')
        if matches & set(self.matches):raise ValueError('Final-test matches overlap development games')
        if any(not (root/'raw'/mid/name).exists() for mid in matches for name in ('match.json','timeline.json')):
            self.final_games_error='Raw final-test games are not included in this cache.';return
        predictions={mid:{} for mid in self.models}
        for prediction in self.final_results['predictions']:
            model=prediction['model']
            if model not in predictions:continue
            key=(prediction['match_id'],prediction['spawn_index'])
            if key in predictions[model]:raise ValueError('Duplicate released final-test prediction')
            predictions[model][key]=prediction
        if any(set(batch)!=set(rows) for batch in predictions.values()):
            raise ValueError('Released predictions do not cover every final-test example')
        self._final_root=root;self._final_predictions=predictions;self.final_match_ids=matches
        self.rows.update(rows)
        for audit in data['opportunity_audit']:
            if audit['match_id'] in matches:self.audits.setdefault(audit['match_id'],[]).append(audit)
        self.starts.update({r['match_id']:r['game_start_ms'] for r in rows.values()})
        self.matches=sorted(self.starts,key=lambda mid:(self.starts[mid],mid),reverse=True)
        self.cohorts.update({mid:'test' for mid in matches})
        from .rank_browsing import load_seed_tiers
        self.seed_tiers.update(load_seed_tiers(self.project,matches,receipt_path=root/'manifests/collection.jsonl'))

    def match_label(self,mid):
        date=datetime.fromtimestamp(self.starts[mid]/1000,timezone.utc).strftime("%b %d, %Y %H:%M UTC")
        tier=' / '.join(t.title() for t in self.seed_tiers.get(mid,())) or 'Unknown'
        cohort={'train':'Training','validation':'Validation','test':'Final test'}.get(self.cohorts.get(mid),'Split unknown')
        return f"Source tier: {tier}  |  {date}  |  {mid}  |  {cohort}"

    def opportunities(self,mid):
        return sorted(self.audits[mid],key=lambda a:a["spawn_index"])

    def prediction(self,mid,index,model_id):
        key=(mid,index)
        if key not in self.rows:return None
        if mid in self.final_match_ids:
            return self._final_predictions[model_id][key]
        if model_id not in self._predictions:
            predictions=predict_features(self.run,[r["features"] for r in self.data["rows"]],model_id=model_id)
            self._predictions[model_id]=dict(zip(((r['match_id'],r['spawn_index']) for r in self.data['rows']),predictions))
        return self._predictions[model_id][key]

    def raw(self,mid):
        if mid not in self._raw:
            folder=self._final_root/'raw'/mid if mid in self.final_match_ids else self.project/"data/raw"/mid
            match,timeline=read_json(folder/"match.json"),read_json(folder/"timeline.json")
            expected=next(r["source_sha256"] for r in self.rows.values() if r["match_id"]==mid)
            if fingerprint({"match":match,"timeline":timeline})!=expected:
                raise ValueError("Cached match changed since feature extraction")
            self._raw[mid]=(match,timeline)
        return self._raw[mid]

    def explanation(self,mid,index,model_id,target):
        import numpy as np
        from .explanations import explain_model
        from .io import file_sha256
        from .modeling import dependencies
        key=(mid,index,model_id,target)
        if key in self._explanations:return self._explanations[key]
        spec=self.models[model_id]
        if model_id not in self._loaded_models:
            joblib,_,sklearn=dependencies()
            path=self.run/f'{model_id}.joblib'
            if sklearn.__version__!=self.protocol['environment']['sklearn'] or file_sha256(path)!=spec['artifact_sha256']:
                raise ValueError('Model artifact or environment changed')
            self._loaded_models[model_id]=joblib.load(path)
        columns=spec['features'];row=self.rows[mid,index]
        reference_rows=[r for r in self.data['rows'] if self.cohorts.get(r['match_id'])=='train']
        reference=np.median([[r['features'][c] for c in columns] for r in reference_rows],axis=0) if reference_rows else None
        result=explain_model(self._loaded_models[model_id],[row['features'][c] for c in columns],columns,target,reference)
        self._explanations[key]=result
        return result
