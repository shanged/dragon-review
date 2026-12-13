"""Offline, initially answer-hidden development annotation review.

This prepares evidence; it never marks its own output as human reviewed.
"""

import argparse
import csv
import json
import random
from pathlib import Path

from .io import fingerprint, read_json, write_json, utc_now

FIELDS = ['case_id', 'expected_label', 'snapshot_valid', 'timing_rule_valid', 'reviewer', 'notes']
ANSWERS = {'blue', 'red', 'neither', 'excluded'}


def prepare(dataset, data_root, output, *, size=50):
    output = Path(output)
    if output.exists():
        raise ValueError('Preserve existing review packets; choose a new directory')
    if dataset['synthetic']:
        raise ValueError('Human review packet requires real development data')
    rng = random.Random(441)
    audits = list(dataset['opportunity_audit'])
    rng.shuffle(audits)
    selected, seen = [], set()

    def take(predicate, count):
        for row in audits:
            key = (row['match_id'], row['spawn_index'])
            if count and key not in seen and predicate(row):
                seen.add(key); selected.append(row); count -= 1

    # Coverage sample, never an evaluation sample or population estimate.
    take(lambda r: r['eligible'] and r['acquisition_ms'] is None, 6)
    take(lambda r: r.get('exclusion_reason') == 'Pre-spawn snapshot too old', 2)
    take(lambda r: r.get('exclusion_reason') == 'incomplete_horizon', 6)
    for label in ('blue', 'red', 'neither'):
        take(lambda r: r['eligible'] and r['label'] == label, 10)
    take(lambda r: r['spawn_index'] == 1, max(0, size - len(selected)))
    take(lambda r: True, max(0, size - len(selected)))
    selected = selected[:size]
    if len(selected) != size:
        raise ValueError('Not enough distinct opportunities for requested packet')
    rng.shuffle(selected)
    cases = []
    rows = {(r['match_id'], r['spawn_index']): r for r in dataset['rows']}
    for number, audit in enumerate(selected, 1):
        folder = Path(data_root)/'raw'/audit['match_id']
        match, timeline = read_json(folder/'match.json'), read_json(folder/'timeline.json')
        events = [e for f in timeline['info']['frames'] for e in f.get('events', [])]
        frames = [f['timestamp'] for f in timeline['info']['frames'] if f['timestamp'] <= audit['spawn_ms']]
        frame = max(frames) if frames else None
        end = min(match['info']['gameDuration']*1000,
                  max([f['timestamp'] for f in timeline['info']['frames']] + [e['timestamp'] for e in events]))
        trace = []
        for event in sorted(events, key=lambda e: e['timestamp']):
            if ((event.get('type') == 'ELITE_MONSTER_KILL' and event.get('monsterType') == 'DRAGON')
                    or event.get('type') == 'GAME_END'):
                trace.append({k: event.get(k) for k in ('timestamp', 'type', 'monsterSubType', 'killerId', 'killerTeamId')})
        automated = audit['label'] if audit['eligible'] else 'excluded'
        cases.append({'case_id': f'case-{number:02d}', 'match_id': audit['match_id'],
                      'spawn_index': audit['spawn_index'], 'patch': match['info']['gameVersion'],
                      'spawn_ms': audit['spawn_ms'], 'horizon_end_ms': audit['horizon_end_ms'],
                      'snapshot_ms': frame, 'snapshot_age_ms': audit['spawn_ms']-frame if frame is not None else None,
                      'duration_ms': match['info']['gameDuration']*1000, 'observed_end_ms': end,
                      'participant_teams': {str(p['participantId']): p['teamId'] for p in match['info']['participants']},
                      'events': trace, 'source_sha256': fingerprint({'match': match, 'timeline': timeline}),
                      'automated_answer': automated, 'exclusion_reason': audit.get('exclusion_reason'),
                      'model_row_present': (audit['match_id'], audit['spawn_index']) in rows})
    packet = {'created_at': utc_now(), 'dataset_sha256': dataset['dataset_sha256'],
              'human_review_completed': False, 'sampling': 'deterministic coverage sample, seed 441',
              'rules': dataset['config']['rules'], 'cases': cases}
    packet['packet_sha256'] = fingerprint(packet)
    write_json(output/'packet.json', packet)
    with (output/'blank-responses.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows({'case_id': c['case_id']} for c in cases)
    content = HTML.replace('__PACKET__', json.dumps(packet).replace('</', '<\\/'))
    (output/'review.html').write_text(content, encoding='utf-8')
    return {'cases': len(cases), 'html': str(output/'review.html'), 'human_review_completed': False}


def check(packet_path, responses):
    packet = read_json(packet_path)
    original = packet.pop('packet_sha256')
    if fingerprint(packet) != original:
        raise ValueError('Review evidence packet was changed')
    with Path(responses).open(newline='', encoding='utf-8-sig') as stream:
        records = list(csv.DictReader(stream))
    by_id = {}
    expected_ids = {c['case_id'] for c in packet['cases']}
    for row in records:
        if row.get('case_id') not in expected_ids or row['case_id'] in by_id:
            raise ValueError('Unknown or duplicate review case')
        by_id[row['case_id']] = row
    incomplete, disagreements = [], []
    for case in packet['cases']:
        row = by_id.get(case['case_id'], {})
        if (row.get('expected_label') not in ANSWERS or row.get('snapshot_valid') not in {'yes','no'}
                or row.get('timing_rule_valid') not in {'yes','no'} or not row.get('reviewer','').strip()):
            incomplete.append(case['case_id']); continue
        expected_snapshot = 'yes' if case['snapshot_age_ms'] is not None and 0 <= case['snapshot_age_ms'] <= packet['rules']['max_snapshot_age_ms'] else 'no'
        if (row['expected_label'] != case['automated_answer'] or row['snapshot_valid'] != expected_snapshot
                or row['timing_rule_valid'] != 'yes'):
            disagreements.append({'case_id': case['case_id'], 'response': row})
    return {'packet_sha256': original, 'responses_sha256': fingerprint(records),
            'cases': len(expected_ids), 'incomplete_cases': incomplete, 'disagreements': disagreements,
            'human_review_completed': not incomplete,
            'ready_for_final_evaluation': not incomplete and not disagreements,
            'limitation': 'Recorded human attestations, not proof of independent observation of exact spawn times.'}


HTML = Path(__file__).with_name('review_template.html').read_text(encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('prepare'); make.add_argument('--dataset', required=True)
    make.add_argument('--data', default='data'); make.add_argument('--output', required=True)
    status = sub.add_parser('check'); status.add_argument('--packet', required=True); status.add_argument('--responses', required=True)
    args = parser.parse_args()
    result = (prepare(read_json(args.dataset), args.data, args.output) if args.command == 'prepare'
              else check(args.packet, args.responses))
    print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
