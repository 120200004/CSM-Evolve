import argparse
import csv
import io
import hashlib
import json
import os
import statistics
from pathlib import Path

import numpy as np
from algorithms.common import check_tour, parse_tsplib, tour_length

parser = argparse.ArgumentParser(description='Validate and rebuild the saved TSP baseline table.')
parser.add_argument('--check', action='store_true', help='Compare rebuilt results with the archive without writing.')
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = ROOT.parents[1]
RESULTS = RELEASE_ROOT / 'data/raw/tsp/baseline_reproduction_39dataset_10run/results'
CSM_RESULTS = RELEASE_ROOT / 'data/raw/tsp/generated_algorithm_10run/results'
OUTPUT = RELEASE_ROOT / 'outputs/tsp/baseline_reproduction_39dataset_10run'
DATA = Path(os.environ.get('TSPLIB_DATA_ROOT', RELEASE_ROOT / 'data/raw/tsplib'))
DATASETS = json.loads((ROOT / 'experiment_protocol.json').read_text(encoding='utf-8'))['datasets']
SEEDS = set(range(20261001, 20261011))
DIST = {d: parse_tsplib(DATA / d)[0] for d in DATASETS}
DATA_HASH = {d: hashlib.sha256((DATA / d).read_bytes()).hexdigest() for d in DATASETS}
SOURCE = {n: hashlib.sha256((ROOT / 'algorithms' / n).read_bytes()).hexdigest() for n in ('common.py', 'methods.py', 'hsdaco_cc.py')}
CSM_ALGORITHMS = tuple(f'algorithm_{index:02d}' for index in range(1, 8))
CSM_SOURCE = {
    name: hashlib.sha256((RELEASE_ROOT / 'tsp/generated_algorithm_10run/algorithms' / f'{name}.py').read_bytes()).hexdigest()
    for name in CSM_ALGORITHMS
}
ARCHIVED_SOURCE_HASHES = {'methods.py': {'650ef68c027efd97914fe599f2e89c828839e8bafb269dae63b061e378077b67', 'fc32d528db69676aa4c2b2bca4611f46353a7f50a7095423a95508b263bcac5a'}, 'hsdaco_cc.py': {'cc037bbc872c4ebd2065044e81d491b2b64d143de562cfc1a4f912ca3e6a5c71'}}

files = [(a, RESULTS / a / 'runs.jsonl') for a in ('acoav', 'hsdaco', 'idcsa3opt')]
for a in ('hsdaco', 'idcsa3opt'):
    files += [(a, f) for f in sorted(RESULTS.glob(f'independent_{a}_*/runs.jsonl'))]
files += [('idcsa3opt', f) for f in sorted((RESULTS / 'independent_idcsa3opt_rat575_original').glob('worker_*/runs.jsonl'))]

valid = {}
validated_records = {}
rejected = []
for algorithm, path in files:
    if not path.exists():
        continue
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        try:
            rec = json.loads(line)
            dataset, seed = rec['dataset'], int(rec['seed'])
            if dataset not in DIST or seed not in SEEDS or rec.get('status') != 'ok' or rec.get('iterations') != 1000 or rec.get('completed_outer_iterations') != 1000 or rec.get('dataset_sha256') != DATA_HASH[dataset]:
                raise ValueError('metadata')
            saved = rec.get('algorithm_source_sha256', {})
            if rec.get('algorithm') != algorithm or any(
                    saved.get(n) not in ARCHIVED_SOURCE_HASHES.get(n, set()) | {value}
                    for n, value in SOURCE.items()):
                raise ValueError('algorithm/source')
            tour = np.asarray(rec['tour'], dtype=np.int64)
            check_tour(tour, len(DIST[dataset]))
            score = int(rec['score'])
            if tour_length(tour, DIST[dataset]) != score:
                raise ValueError('score')
            key = (algorithm, dataset, seed)
            if key in valid and valid[key] != score:
                raise ValueError('conflicting duplicate')
            valid[key] = score
            validated_records.setdefault(key, {'algorithm_version': algorithm, **rec})
        except Exception as exc:
            rejected.append((str(path), number, str(exc)))

if rejected:
    raise RuntimeError(f'{len(rejected)} rejected records; first: {rejected[:5]}')

csm_valid = {}
for algorithm in CSM_ALGORITHMS:
    path = CSM_RESULTS / algorithm / 'runs.jsonl'
    if not path.is_file():
        raise RuntimeError(f'Missing CSM-Evolve run records: {path}')
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        rec = json.loads(line)
        if rec.get('status') != 'ok' or rec.get('source_sha256') != CSM_SOURCE[algorithm]:
            continue
        dataset, seed = rec['dataset'], int(rec['seed'])
        if (rec.get('algorithm') != algorithm or dataset not in DIST or seed not in SEEDS
                or rec.get('completed_outer_iterations') != 1000
                or rec.get('dataset_sha256') != DATA_HASH[dataset]):
            raise RuntimeError(f'Invalid CSM-Evolve record: {path}:{number}')
        tour = np.asarray(rec['tour'], dtype=np.int64)
        check_tour(tour, len(DIST[dataset]))
        score = int(rec['score'])
        if tour_length(tour, DIST[dataset]) != score:
            raise RuntimeError(f'Invalid CSM-Evolve tour score: {path}:{number}')
        key = (algorithm, dataset, seed)
        if key in csm_valid and csm_valid[key] != score:
            raise RuntimeError(f'Conflicting CSM-Evolve records: {path}:{number}')
        csm_valid[key] = score

csm_means = {}
for dataset in DATASETS:
    complete = [
        statistics.mean(csm_valid[algorithm, dataset, seed] for seed in sorted(SEEDS))
        for algorithm in CSM_ALGORITHMS
        if all((algorithm, dataset, seed) in csm_valid for seed in SEEDS)
    ]
    if not complete:
        raise RuntimeError(f'No complete CSM-Evolve candidate: {dataset}')
    csm_means[dataset] = f'{min(complete):.2f}'

with (RESULTS / 'unified_baseline_table.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = [row['dataset'] for row in csv.DictReader(stream)]
if [name + '.tsp' for name in rows] != DATASETS:
    raise RuntimeError('Invalid dataset order in saved table')

algorithms = ('acoav', 'hsdaco', 'idcsa3opt')
expected = {(algorithm, dataset, seed) for algorithm in algorithms for dataset in DATASETS for seed in SEEDS}
if set(valid) != expected:
    raise RuntimeError(f'Missing {len(expected - set(valid))} baseline trials')

header = ['dataset', 'CSM-Evolve_mean', 'ACOAV_mean_sample_SD', 'HSDACO_mean_sample_SD',
          'original_IDCSA+3-Opt_mean_sample_SD']

def cell(scores):
    return f'{statistics.mean(scores):.2f} ± {statistics.stdev(scores):.2f}'


table = io.StringIO(newline='')
writer = csv.writer(table)
writer.writerow(header)
for name in rows:
    dataset = name + '.tsp'
    writer.writerow([name, csm_means[dataset], *(cell([valid[a, dataset, seed] for seed in sorted(SEEDS)]) for a in algorithms)])
runs = ''.join(
    json.dumps(validated_records[a, d, seed], ensure_ascii=False, separators=(',', ':')) + '\n'
    for a in algorithms for d in DATASETS for seed in sorted(SEEDS)
)
artifacts = {
    'unified_baseline_table.csv': table.getvalue().encode('utf-8-sig'),
    'unified_baseline_runs.jsonl': runs.encode('utf-8'),
}
if args.check:
    for name, content in artifacts.items():
        if content != (RESULTS / name).read_bytes():
            raise RuntimeError(f'Recomputed output differs from saved {name}')
else:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (OUTPUT / name).write_bytes(content)
print(f'{len(rows)} instances, {len(valid)} validated baseline trials')
