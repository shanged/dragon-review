"""Process and release a separately collected prospective cohort exactly once."""

import argparse
import csv
import json
from pathlib import Path

from .annotation import LABELS
from .dataset import build
from .final_protocol import DEFAULT, verify, annotation_readiness
from .io import file_sha256, fingerprint, read_json, write_json, utc_now
from .modeling import dependencies, metrics, paired_bootstrap, predict_features, require_classes


def reviewed_plan(project, plan_path):
    project = Path(project)
    plan = verify(project, plan_path)
    return plan, annotation_readiness(project,plan)


def raw_manifest(root):
    return {str(p.relative_to(root)): file_sha256(p) for p in sorted((root/'raw').glob('*/*.json'))}


def process(project, plan_path):
    project = Path(project); plan, review = reviewed_plan(project, plan_path)
    root = project/plan['test_root']
    if not (root/'collection-result.json').exists():
        raise ValueError('Test games have not been collected yet. Collect after the frozen test window closes, then process them.')
    result = read_json(root/'collection-result.json')
    if result.get('failed') or result.get('completed', 0) < 1:
        raise ValueError('Require a completed collection receipt with no failed downloads')
    if (root/'TEST_RELEASED.json').exists():
        raise ValueError('Test already exposed; do not reprocess it')
    if any(p.name in plan['existing_match_ids'] for p in (root/'raw').iterdir()):
        raise ValueError('Previously cached development match found in holdout')
    output = root/'processed-v1.json'
    # Existing builders preserve exclusions and refuse overwriting old datasets.
    summary = build(plan['test_collection'], root, output)
    record = {'created_at': utc_now(), 'plan_sha256': plan['plan_sha256'],
              'dataset_file_sha256': file_sha256(output), 'raw_files': raw_manifest(root),
              'validation_evidence_sha256': review['evidence_sha256'],
              'test_results_released': False}
    write_json(root/'processing-receipt.json', record)
    return {'processed_matches': summary['usable_matches'], 'opportunities': summary['examples'],
            'test_results_released': False, 'note': 'No class counts or model scores released by processing.'}


def validate_processed(project, plan_path):
    project = Path(project); plan, review = reviewed_plan(project, plan_path)
    root = project/plan['test_root']; receipt = read_json(root/'processing-receipt.json')
    if (receipt['plan_sha256'] != plan['plan_sha256']
            or receipt['dataset_file_sha256'] != file_sha256(root/'processed-v1.json')
            or receipt['validation_evidence_sha256'] != review['evidence_sha256']
            or receipt['raw_files'] != raw_manifest(root)):
        raise ValueError('Frozen cohort, review responses, or processing receipt changed')
    dataset = read_json(root/'processed-v1.json')
    actual = fingerprint({k: dataset[k] for k in ('config','synthetic','rows')})
    if (dataset['synthetic'] or dataset['dataset_sha256'] != actual
            or dataset['config'] != plan['test_collection']):
        raise ValueError('Prospective dataset provenance mismatch')
    rows = dataset['rows']; keys = [(r['match_id'], r['spawn_index']) for r in rows]
    if not rows or len(keys) != len(set(keys)):
        raise ValueError('Missing or duplicate prospective opportunities')
    if any(r['match_id'] in plan['existing_match_ids']
           or not plan['test_collection']['start_time']*1000 <= r['game_start_ms'] < plan['test_collection']['end_time']*1000
           for r in rows):
        raise ValueError('Prospective play-time window or development overlap violation')
    return plan, root, dataset


def claim_release(root, plan):
    # Exclusive, cohort-level claim prevents re-release by changing output dirs.
    with (Path(root)/'TEST_RELEASED.json').open('x', encoding='utf-8') as stream:
        json.dump({'at': utc_now(), 'plan_sha256': plan['plan_sha256'],
                   'note': 'Any failure after this point counts as test exposure; document it before recovery.'}, stream)


def release(project, plan_path):
    project = Path(project); plan, root, dataset = validate_processed(project, plan_path)
    rows = dataset['rows']; require_classes(rows, 'prospective test')
    _, np, sklearn = dependencies()
    run = project/plan['active_at_freeze']['run']; fitted = read_json(run/'protocol.json')
    if fitted['environment']['sklearn'] != sklearn.__version__:
        raise ValueError('Inference environment differs from the frozen training environment')
    require = {m['id']: m for m in fitted['models']}
    if set(require) != set(plan['model_ids']) or fitted['selected_id'] != plan['selected_id']:
        raise ValueError('Frozen model registry differs')
    if any(set(require[mid]['features']) - set(rows[0]['features']) for mid in plan['model_ids']):
        raise ValueError('Test feature schema lacks frozen model inputs')
    claim_release(root, plan)
    y = [r['label'] for r in rows]
    gold = ['blue' if r['baseline_gold_diff'] > 0 else 'red' if r['baseline_gold_diff'] < 0 else 'neither' for r in rows]
    scores = {'gold_lead': metrics(y, gold)}; predictions = []
    selected = None
    for mid in plan['model_ids']:
        output = predict_features(run, [r['features'] for r in rows], model_id=mid)
        probs = np.array([[p['probabilities'][label] for label in LABELS] for p in output])
        predicted = [p['prediction'] for p in output]
        scores[mid] = metrics(y, predicted, probs)
        if mid == plan['selected_id']: selected = predicted
        predictions.extend({'match_id': r['match_id'], 'spawn_index': r['spawn_index'],
                            'game_start_ms': r['game_start_ms'], 'snapshot_age_ms': r['snapshot_age_ms'],
                            'model': mid, 'actual': r['label'], **p} for r, p in zip(rows, output))
    result = {'created_at': utc_now(), 'scope': 'prospective_final_test',
              'plan_sha256': plan['plan_sha256'], 'dataset_sha256': dataset['dataset_sha256'],
              'selected_id': plan['selected_id'], 'models_refitted': False,
              'metrics': scores, 'predictions': predictions,
              'primary_comparison': paired_bootstrap(rows, selected, gold,
                  replicates=plan['evaluation']['bootstrap_replicates'], seed=plan['evaluation']['seed'])}
    write_json(root/'test-results-v1.json', result)
    with (root/'comparison.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model','description','balanced_accuracy','macro_f1','accuracy','log_loss','scope'])
        for mid, score in scores.items():
            desc = 'Gold-lead rule' if mid == 'gold_lead' else require[mid]['family']+' / '+require[mid]['feature_set']
            writer.writerow([mid,desc,score['balanced_accuracy'],score['macro_f1'],score['accuracy'],score.get('log_loss',''),'prospective_final_test'])
    return {'scope': result['scope'], 'selected_id': plan['selected_id'],
            'selected_metrics': scores[plan['selected_id']], 'primary_comparison': result['primary_comparison'],
            'test_results_released': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['process','release'])
    parser.add_argument('--plan', default=str(DEFAULT))
    args = parser.parse_args()
    try:
        operation = process if args.command == 'process' else release
        print(json.dumps(operation(Path.cwd(), args.plan), indent=2))
    except (ValueError, RuntimeError, OSError) as error:
        print('Stopped: '+str(error)); raise SystemExit(2) from None


if __name__ == '__main__': main()
