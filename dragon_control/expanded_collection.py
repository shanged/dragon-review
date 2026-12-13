"""Resumable development collection; checkpoints seed sampling one tier at a time."""

import copy
from pathlib import Path

from .io import fingerprint, read_json, write_json
from .riot import RiotClient, collect, sample_seeds


CONFIG = Path('configs/expanded-collection-2026-12-03-v1.json')


def main():
    config = read_json(CONFIG)
    state = Path('data/manifests/expanded-2026-12-03-v1')
    plan = state / 'plan.json'
    signature = fingerprint(config)
    if plan.exists():
        if read_json(plan)['config_sha256'] != signature:
            raise ValueError('Frozen collection plan changed; use a new version')
    else:
        write_json(plan, {'config_sha256': signature, 'config': config})
    client = RiotClient(interval=config['minimum_request_interval_seconds'])
    seeds = []
    for tier in config['seed_sampling']['tiers']:
        path = state / f'seeds-{tier}.local.json'
        if not path.exists():
            one = copy.deepcopy(config)
            one['seed_sampling']['tiers'] = [tier]
            print(f'Sampling active {tier} accounts...', flush=True)
            sample_seeds(one, path, client=client)
        seeds.extend(read_json(path))
    # Never print player identifiers or credentials.
    write_json(state / 'seeds.local.json', seeds)
    print(f'Frozen {len(seeds)} public accounts across ten tiers. Starting match collection.', flush=True)
    result = collect(config, seeds, 'data', client=client)
    write_json(state / 'result.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        print(f'Collection stopped: {error}', flush=True)
        raise SystemExit(2) from None
