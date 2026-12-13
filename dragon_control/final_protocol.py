"""Freeze a later-cohort protocol without inspecting test outcomes or refitting.

Collection is isolated from development caches. This module deliberately does
not release metrics; annotation review and a separate one-time release remain.
"""

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

from .human_review import check as check_review
from .io import file_sha256, fingerprint, read_json, write_json, utc_now
from .riot import collect

DEFAULT = Path('configs/final-evaluation-v2.json')
REVIEW = Path('results/human-review-v1/packet.json')
SEEDS = Path('data/manifests/expanded-2026-12-03-v1/seeds.local.json')
SOURCE = ['dragon_control/annotation.py', 'dragon_control/features.py', 'dragon_control/dataset.py']


def epoch(value):
    date = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if date.tzinfo is None:
        raise ValueError('Use an explicit timezone for cohort boundaries')
    return int(date.timestamp())


def freeze(project, output, start, end, *, now=None):
    project, output = Path(project), Path(output)
    if output.exists():
        raise ValueError('Protocol exists; do not overwrite frozen decisions')
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    start, end = epoch(start), epoch(end)
    if not now < start < end:
        raise ValueError('Freeze the protocol before the future test window starts')
    active = read_json(project/'configs/active-review.json')
    protocol_path = project/active['run']/'protocol.json'
    fitted = read_json(protocol_path)
    unsigned = dict(fitted); signature = unsigned.pop('protocol_sha256')
    if fingerprint(unsigned) != signature or fitted['synthetic']:
        raise ValueError('Require an unchanged real fitted model protocol')
    dataset = read_json(project/active['dataset'])
    actual = fingerprint({k: dataset[k] for k in ('config','synthetic','rows')})
    if fitted['dataset_sha256'] != actual or dataset['dataset_sha256'] != actual:
        raise ValueError('Active dataset and model differ')
    if read_json(project/REVIEW)['dataset_sha256'] != dataset['dataset_sha256']:
        raise ValueError('Review packet must cover the selected development dataset')
    files = [active['dataset'], str(Path(active['run'])/'protocol.json'), str(REVIEW), str(SEEDS)] + SOURCE
    split_files = [p for p in (project/'data/manifests').glob('*.json')
                   if read_json(p).get('split_sha256') == fitted['split_sha256']]
    if len(split_files) != 1:
        raise ValueError('Require one matching frozen development split manifest')
    files.append(str(split_files[0].relative_to(project)))
    for model in fitted['models']:
        name = str(Path(active['run'])/(model['id']+'.joblib'))
        if file_sha256(project/name) != model['artifact_sha256']:
            raise ValueError('Frozen model artifact changed')
        files.append(name)
    test_config = copy.deepcopy(dataset['config'])
    test_config.update(start_time=start, end_time=end, data_role='prospective_final_test',
                       require_roster_dragon_credit=True, quarantined_matches={},
                       target_matches=250, matches_per_seed=10, max_data_bytes=500_000_000,
                       show_progress=True)
    plan = {'created_at': utc_now(), 'status': 'frozen_pending_human_review',
            'active_at_freeze': active, 'selected_id': fitted['selected_id'],
            'model_ids': [m['id'] for m in fitted['models']],
            'bindings': {name: file_sha256(project/name) for name in files},
            'test_collection': test_config, 'test_root': 'data/holdout-december-v1',
            'seeds_path': str(SEEDS), 'review_packet': str(REVIEW),
            'responses_path': 'results/human-review-v1/human-review-responses.csv',
            'existing_match_ids': sorted(p.name for p in (project/'data/raw').iterdir() if p.is_dir()),
            'sampling': 'Reuse the frozen 60 NA ranked seeds, six per sampling-time tier. Round-robin deduplicated histories in the fixed play-time window. Target 250 complete raw pairs, not 250 outcome-selected or eligible games.',
            'stop_rule': 'Target reached, histories exhausted, storage limit, or API failure. Never extend based on labels or score. Invalid/short games excluded by frozen rules after collection; do not refill based on outcomes.',
            'storage': {'generated_ceiling_bytes': 2_950_000_000, 'processing_reserve_bytes': 50_000_000,
                        'holdout_root_cap_bytes': 500_000_000},
            'evaluation': {'refit': False, 'primary_metric': 'balanced_accuracy',
                           'secondary': ['macro_f1', 'accuracy', 'per_class_recall', 'confusion_matrix', 'log_loss'],
                           'primary_comparison': 'selected frozen model minus gold-lead rule',
                           'bootstrap_unit': 'whole_match', 'bootstrap_replicates': 2000, 'seed': 441,
                           'all_three_classes_required': True, 'release_once': True,
                           'descriptive_slices': ['first_vs_later', 'snapshot_age', 'sampling_tier_context'],
                           'no_reselection_on_test': True},
            'limitations': ['Current models stay fitted to development training matches only; no train+validation refit.',
                           'Repeated players across cohorts are possible; measure and report overlap.',
                           'Sampling-time seed tier is not historical lobby rank.',
                           'Patch scope remains explicit; no automatic rule expansion on a new patch.',
                           'Resolve human-review disagreements before processing/releasing test results; any method changes require a documented new protocol before test exposure.']}
    plan['plan_sha256'] = fingerprint(plan)
    write_json(output, plan)
    return {'protocol': str(output), 'selected_id': plan['selected_id'],
            'start_utc': datetime.fromtimestamp(start, timezone.utc).isoformat(),
            'end_utc': datetime.fromtimestamp(end, timezone.utc).isoformat(),
            'test_results_released': False}


def verify(project, plan_path):
    project = Path(project)
    plan = read_json(plan_path)
    unsigned = dict(plan); signature = unsigned.pop('plan_sha256')
    if fingerprint(unsigned) != signature:
        raise ValueError('Frozen final protocol changed')
    for name, expected in plan['bindings'].items():
        if file_sha256(project/name) != expected:
            raise ValueError('Frozen input changed: '+name)
    return plan


def annotation_readiness(project, plan):
    project=Path(project)
    policy=plan.get('annotation_validation',{})
    if policy.get('mode')=='automated_development_audit':
        from .automated_validation import verify_evidence
        fitted=read_json(project/plan['active_at_freeze']['run']/'protocol.json')
        return verify_evidence(project,policy['evidence_path'],fitted['dataset_sha256'])
    responses=project/plan['responses_path']
    if not responses.exists():
        raise ValueError('Human review responses are missing; export the review CSV before holdout processing or release')
    result=check_review(project/plan['review_packet'],responses)
    if not result['ready_for_final_evaluation']:
        raise ValueError('Complete and resolve the human annotation review before holdout processing or release')
    return {**result,'mode':'human_annotation_review','evidence_sha256':result['responses_sha256']}


def revise_validation(project, previous, evidence, output, *, now=None):
    """Explicit pre-exposure amendment; never rewrite the original protocol."""
    project,output=Path(project),Path(output)
    if output.exists():raise ValueError('Revised protocol exists; do not overwrite it')
    plan=verify(project,previous)
    now=datetime.now(timezone.utc).timestamp() if now is None else now
    root=project/plan['test_root']
    if now>=plan['test_collection']['start_time'] or (root/'raw').exists() or (root/'TEST_RELEASED.json').exists():
        raise ValueError('Validation policy revision requires a future, uncollected test cohort')
    from .automated_validation import verify_evidence
    fitted=read_json(project/plan['active_at_freeze']['run']/'protocol.json')
    checked=verify_evidence(project,evidence,fitted['dataset_sha256'])
    old_hash=plan.pop('plan_sha256')
    plan.update(created_at=utc_now(),status='frozen_automated_validation',
        supersedes={'path':str(previous),'plan_sha256':old_hash},
        revision_reason='Replace a project-imposed repetitive manual form gate with documented raw-event consistency checks before test collection. No feature, model, label rule, sampling, time window, or evaluation metric changes.',
        annotation_validation={'mode':'automated_development_audit','evidence_path':str(evidence),
                               'human_review_required':False,'human_review_completed':False,
                               'optional_user_learning_check':'Understand a few worked examples; form completion is optional.',
                               'limitations':checked['limitations']})
    for name in (str(evidence),'dragon_control/automated_validation.py'):
        plan['bindings'][name]=file_sha256(project/name)
    plan['limitations']=[x for x in plan['limitations'] if not x.startswith('Resolve human-review')]
    plan['limitations']+=checked['limitations']
    plan['plan_sha256']=fingerprint(plan)
    write_json(output,plan)
    return {'protocol':str(output),'supersedes':str(previous),'models_and_test_window_unchanged':True,
            'human_form_required':False,'test_results_released':False}


def collect_holdout(project, plan_path, *, now=None, client=None):
    project = Path(project)
    plan = verify(project, plan_path)
    config = copy.deepcopy(plan['test_collection'])
    now = datetime.now(timezone.utc).timestamp() if now is None else now
    if now < config['end_time']:
        raise ValueError('Test window is not closed. Collect after '+datetime.fromtimestamp(config['end_time'], timezone.utc).isoformat())
    root = project/plan['test_root']
    # Keep total generated project data below the user's budget, not just this folder.
    generated = sum(p.stat().st_size for name in ('data','artifacts','results','assets')
                    for p in (project/name).rglob('*') if p.is_file() and not p.is_relative_to(root))
    available = plan['storage']['generated_ceiling_bytes'] - generated - plan['storage']['processing_reserve_bytes']
    config['max_data_bytes'] = min(config['max_data_bytes'], available)
    if config['max_data_bytes'] < 10_000_000:
        raise ValueError('Insufficient remaining storage for holdout collection')
    # A single writer is needed for a meaningful byte budget. Clear a stale lock
    # manually only after confirming the previous process has stopped.
    root.mkdir(parents=True, exist_ok=True)
    lock = root/'COLLECTION.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(utc_now())
    try:
        result = collect(config, read_json(project/plan['seeds_path']), root, client=client)
        if any((root/'raw'/mid).exists() for mid in plan['existing_match_ids']):
            raise ValueError('Holdout contains a previously cached development match; do not evaluate')
        write_json(root/'collection-result.json', result)
        return {**result, 'test_results_released': False, 'isolated_root': str(root)}
    finally:
        lock.unlink()


def status(project, plan_path):
    project = Path(project); plan = verify(project, plan_path)
    try:review=annotation_readiness(project,plan)
    except (ValueError,OSError) as error:
        review={'ready_for_final_evaluation':False,'human_review_completed':False,'reason':str(error)}
    receipt = project/plan['test_root']/'collection-result.json'
    return {'protocol_valid': True, 'annotation_validation': review,
            'human_review_required':plan.get('annotation_validation',{}).get('human_review_required',True),
            'collection': read_json(receipt) if receipt.exists() else 'not collected',
            'test_results_released': (project/plan['test_root']/'TEST_RELEASED.json').exists(),
            'test_results_completed': (project/plan['test_root']/'test-results-v1.json').exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze','status','collect','revise-validation'])
    parser.add_argument('--plan', default=str(DEFAULT))
    parser.add_argument('--start', default='2026-12-05T00:00:00Z')
    parser.add_argument('--end', default='2026-12-07T00:00:00Z')
    parser.add_argument('--previous',default='configs/final-evaluation-v1.json')
    parser.add_argument('--evidence',default='results/automated-development-validation-v1.json')
    args = parser.parse_args()
    try:
        result = (revise_validation(Path.cwd(),args.previous,args.evidence,args.plan) if args.command=='revise-validation'
                  else freeze(Path.cwd(), args.plan, args.start, args.end) if args.command == 'freeze'
                  else collect_holdout(Path.cwd(), args.plan) if args.command == 'collect'
                  else status(Path.cwd(), args.plan))
        print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError) as error:
        print('Stopped: '+str(error)); raise SystemExit(2) from None


if __name__ == '__main__': main()
