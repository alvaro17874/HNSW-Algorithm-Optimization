"""Isolated, paired, single-threaded original/adaptive SIFT experiments."""
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(variant):
    if variant == 'adaptive_diag_off':
        variant = 'adaptive_diag'
    folder = ROOT / f'build_compare_{variant}'
    manifest = json.loads((folder / 'manifest.json').read_text())
    for path, key in [(folder / 'hnswlib' / manifest['algorithm_header'],
                       'compiled_header_sha256' if variant == 'adaptive_diag' else 'algorithm_sha256'),
                      (ROOT / 'hnswlib' / manifest['algorithm_header'], 'algorithm_sha256'),
                      (folder / 'python_bindings/bindings.cpp', 'generated_bindings_sha256'),
                      (folder / 'hnswlib/hnswlib.h', 'umbrella_sha256'),
                      (folder / 'setup.py', 'setup_sha256')]:
        if sha(path) != manifest[key]:
            raise RuntimeError(f'Stale/modified sources: {path}; prepare and rebuild both variants')
    sys.path.insert(0, str(folder))
    module = importlib.import_module('hnswlib')
    if Path(module.__file__).resolve().parent != folder:
        raise RuntimeError(f'Wrong extension: {module.__file__}')
    keys = ['variant', 'algorithm_header', 'algorithm_sha256', 'bindings_sha256', 'setup_sha256']
    if variant == 'adaptive_diag':
        keys.append('compiled_header_sha256')
    for key in keys:
        if getattr(module, key, None) != manifest[key]:
            raise RuntimeError(f'Incorrect or stale binary ({key}); rebuild with --force')
    if variant.startswith('adaptive'):
        config = module.adaptive_configuration()
        if config != dict(enabled=True, ef_low=64, ef_high=0, tail_min_improvements=2):
            raise RuntimeError(f'Unexpected adaptive defaults: {config}')
    print(f'Loaded {variant}: {module.__file__}; SHA256={module.algorithm_sha256}', flush=True)
    return module


def worker(args):
    import numpy as np
    module = load(args.variant)
    if args.verify:
        index = module.Index(space='l2', dim=4)
        data = np.random.default_rng(42).random((256, 4), dtype=np.float32)
        index.init_index(max_elements=len(data), M=16, ef_construction=200, random_seed=42)
        index.set_num_threads(1)
        if args.variant == 'adaptive_diag':
            index.set_adaptive_diagnostics(True)
        index.add_items(data, num_threads=1)
        labels, _ = index.knn_query(data[:10], k=1, num_threads=1)
        assert np.array_equal(labels[:, 0], np.arange(10))
        if args.variant == 'adaptive_diag':
            assert index.get_adaptive_diagnostics()['low_calls'] == len(data) - 1
        print('Import, compiled identity, runtime defaults and 256-vector smoke test OK', flush=True)
        return
    # Eager loads: no disk page faults from mmap during measured operations.
    data = np.load(args.cache / 'train.npy')
    queries = np.load(args.cache / 'test.npy')
    truth = np.load(args.cache / 'truth.npy')
    index = module.Index(space='l2', dim=data.shape[1])
    start = time.perf_counter()
    index.init_index(max_elements=len(data), M=args.M, ef_construction=args.ef_construction,
                     random_seed=args.seed)
    init = time.perf_counter() - start
    index.set_num_threads(1)
    if args.variant == 'adaptive_diag':
        index.set_adaptive_diagnostics(True)
    start = time.perf_counter()
    index.add_items(data, num_threads=1)
    build = time.perf_counter() - start
    diagnostics = index.get_adaptive_diagnostics() if args.variant == 'adaptive_diag' else None
    if diagnostics:
        calls, retries = diagnostics['low_calls'], diagnostics['retry_calls']
        if calls != len(data) - 1 or not 0 <= retries <= calls:
            raise RuntimeError(f'Unexpected diagnostic counts: {diagnostics}')
        diagnostics.update(low_only=calls-retries, low_only_percent=100*(calls-retries)/calls,
                           retry_percent=100*retries/calls,
                           retry_percent_all_insertions=100*retries/len(data),
                           first_insertion_without_search=1,
                           retry_fraction_level0_distances=diagnostics['retry_distances'] / max(
                               1, diagnostics['low_distances'] + diagnostics['retry_distances']),
                           retry_percent_add_time=100*diagnostics['retry_seconds']/build)
    index_hash = None
    if args.fingerprint:
        binary = args.output.with_suffix('.index.bin')
        index.save_index(str(binary))
        index_hash = sha(binary)
        binary.unlink()
    rows = []
    for ef in args.ef_search:
        index.set_ef(ef)
        index.knn_query(queries[:min(100, len(queries))], k=10, num_threads=1)
        timings = []
        for repeat in range(args.search_repeats):
            start = time.perf_counter()
            labels, _ = index.knn_query(queries, k=10, num_threads=1)
            timings.append(time.perf_counter() - start)
        recall = float(np.any(labels[:, :, None] == truth[:, None, :], axis=2).mean())
        rows.append(dict(variant=args.variant, ef_construction=args.ef_construction,
                         ef_search=ef, seed=args.seed, M=args.M, n=len(data), queries=len(queries),
                         threads=1, k=10, init_seconds=init, add_seconds=build,
                         construction_seconds=init + build, recall_at_10=recall,
                         search_seconds=statistics.median(timings),
                         search_ms_per_query=statistics.median(timings) * 1000 / len(queries),
                         search_mean_ms_per_query=statistics.mean(timings) * 1000 / len(queries),
                         diagnostics=diagnostics, index_sha256=index_hash,
                         search_pass_seconds=timings, module=module.__file__,
                         binary_sha256=sha(Path(module.__file__)),
                         algorithm_sha256=module.algorithm_sha256))
    args.output.write_text(json.dumps(rows, indent=2), encoding='utf-8')


def child(arguments):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *map(str, arguments)], check=True)


def run(args):
    import h5py
    import numpy as np
    if args.output.exists():
        raise ValueError('Output already exists: choose a new directory to preserve previous results')
    # Verify each extension in a fresh process before preparing the dataset.
    variants = ['original', 'adaptive'] + (['adaptive_diag'] if args.diagnostics else [])
    for variant in variants:
        child(['--worker', '--verify', '--variant', variant])
    args.output.mkdir(parents=True)
    cache = args.output / 'data'
    cache.mkdir()
    with h5py.File(args.dataset, 'r') as f:
        if args.full and (f['train'].shape != (1000000, 128) or f['test'].shape != (10000, 128)):
            raise ValueError('Expected SIFT1M: train=(1000000,128), test=(10000,128)')
        data = np.asarray(f['train'][:] if args.full else f['train'][:args.limit], dtype=np.float32, order='C')
        queries = np.asarray(f['test'][:args.queries], dtype=np.float32, order='C')
        if len(data) < 10 or not len(queries) or (not args.full and len(data) != args.limit):
            raise ValueError('Invalid train/query sizes')
        if args.full:
            truth = np.asarray(f['neighbors'][:len(queries), :10], dtype=np.int64)
            if truth.shape != (len(queries), 10) or truth.min() < 0 or truth.max() >= len(data):
                raise ValueError('Invalid full-dataset ground truth')
        else:
            print('Computing exact subset ground truth (excluded from all timings)...', flush=True)
            module = load('original')
            exact = module.BFIndex(space='l2', dim=data.shape[1])
            exact.init_index(max_elements=len(data))
            exact.set_num_threads(1)
            exact.add_items(data)
            truth, _ = exact.knn_query(queries, k=10, num_threads=1)
            del exact
    for name, array in [('train', data), ('test', queries), ('truth', truth)]:
        np.save(cache / f'{name}.npy', array)
    del data, queries, truth
    configurations = [('original', 64), ('original', 100), ('original', 200), ('adaptive', 200)]
    if args.diagnostics:
        configurations += [('adaptive_diag_off', 200), ('adaptive_diag', 200)]
    width = len(configurations)
    rng = random.Random(args.order_seed)
    schedule = []
    # Each complete block places every configuration in every position once.
    for block in range((args.repeats + width - 1) // width):
        order = configurations.copy()
        rng.shuffle(order)
        schedule.extend([order[offset:] + order[:offset] for offset in range(width)])
    metadata = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                    processor=platform.processor(), dataset=str(args.dataset.resolve()),
                    dataset_sha256=sha(args.dataset),
                    data_sha256={p.name: sha(p) for p in cache.glob('*.npy')},
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    schedule=schedule[:args.repeats], environment={k: os.environ[k] for k in
                        ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    all_rows = []
    for rep in range(args.repeats):
        # Same seed for the four configurations in each paired repetition.
        seed = args.seed + rep if args.vary_seeds else args.seed
        for position, (variant, ef) in enumerate(schedule[rep]):
            result = args.output / f'run_{rep + 1:02d}_{variant}_{ef}.json'
            print(f'Repetition {rep+1}/{args.repeats}, position {position+1}: {variant}, ef={ef}', flush=True)
            child(['--worker', '--variant', variant, '--cache', cache, '--output', result,
                   '--M', args.M, '--ef-construction', ef, '--seed', seed,
                   '--search-repeats', args.search_repeats, '--ef-search', *args.ef_search,
                   *(['--fingerprint'] if args.diagnostics else [])])
            rows = json.loads(result.read_text())
            for row in rows:
                row.update(repetition=rep + 1, position=position + 1)
            all_rows.extend(rows)
            (args.output / 'raw.json').write_text(json.dumps(all_rows, indent=2), encoding='utf-8')
            if args.cooldown:
                time.sleep(args.cooldown)
    summary = []
    for variant, ef in configurations:
        for ef_search in args.ef_search:
            group = [r for r in all_rows if (r['variant'], r['ef_construction'], r['ef_search']) == (variant, ef, ef_search)]
            row = dict(variant=variant, ef_construction=ef, ef_search=ef_search, repetitions=len(group))
            for metric in ('construction_seconds', 'add_seconds', 'recall_at_10', 'search_ms_per_query',
                           'search_mean_ms_per_query'):
                values = [r[metric] for r in group]
                row.update({f'{metric}_{key}': float(value) for key, value in
                            [('median', np.median(values)), ('min', min(values)), ('max', max(values)),
                             ('q25', np.percentile(values, 25)), ('q75', np.percentile(values, 75))]})
            # Ratios > 1 mean the adaptive configuration is faster in paired runs.
            for metric in ('construction_seconds', 'search_ms_per_query'):
                ratios = []
                for r in group:
                    adaptive = next(a for a in all_rows if a['variant'] == 'adaptive' and
                                    a['repetition'] == r['repetition'] and a['ef_search'] == ef_search)
                    ratios.append(r[metric] / adaptive[metric])
                row[f'{metric}_paired_speedup_adaptive_median'] = statistics.median(ratios)
            summary.append(row)
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Completed: {args.output / "summary.csv"}', flush=True)
    from report_adaptive import report
    report(args.output, args.recall_target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--verify', action='store_true', help='Only verify imports and run a tiny smoke test')
    p.add_argument('--variant', choices=['original', 'adaptive', 'adaptive_diag', 'adaptive_diag_off'], default='adaptive')
    p.add_argument('--diagnostics', action='store_true', help='Add diagnostic-off/on builds; use repeats multiple of 6')
    p.add_argument('--fingerprint', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--recall-target', type=float, default=0.95, help='Recall target for the generated report')
    p.add_argument('--cache', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--dataset', type=Path, default=ROOT.parent / 'datasets/sift-128-euclidean.hdf5')
    size = p.add_mutually_exclusive_group()
    size.add_argument('--full', action='store_true', help='Use and validate full SIFT1M')
    size.add_argument('--limit', type=int, default=20000)
    p.add_argument('--queries', type=int, help='Default: all dataset queries')
    p.add_argument('--M', type=int, default=16)
    p.add_argument('--ef-construction', type=int, default=200, help=argparse.SUPPRESS)
    p.add_argument('--ef-search', type=int, nargs='+', default=[10, 25, 50, 100, 200, 400])
    p.add_argument('--search-repeats', type=int, default=5)
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--order-seed', type=int, default=2026)
    p.add_argument('--vary-seeds', action='store_true', help='Use seed+repetition; paired across variants')
    p.add_argument('--cooldown', type=float, default=2)
    args = p.parse_args()
    if args.repeats < 1 or args.search_repeats < 1 or min(args.ef_search) < 10 or args.M < 2 or args.cooldown < 0:
        p.error('Invalid repetitions, ef_search (>=10), M (>=2) or cooldown')
    if args.queries is not None and args.queries < 1:
        p.error('--queries must be positive')
    if not 0 < args.recall_target <= 1:
        p.error('--recall-target must be in (0,1]')
    if not args.worker and not args.verify and args.repeats % (6 if args.diagnostics else 4):
        p.error('--repeats must be a multiple of 6 with diagnostics, otherwise a multiple of 4')
    if args.worker or args.verify:
        worker(args)
    else:
        if args.output is None:
            p.error('--output required')
        run(args)


if __name__ == '__main__':
    main()
