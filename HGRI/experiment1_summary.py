import csv
import json
import statistics
import time
from pathlib import Path

from experiment1_base import HISTORY, RUN, partitions, write_json
from experiment1_calibrate import CONTROLS, HIGH, LOW


SEEDS = (42, 43, 44)
METHODS = LOW + HIGH + CONTROLS
INTERVENTIONS = LOW[1:] + HIGH


def read_json(path):
    with path.open() as handle:
        return json.load(handle)


def mean(values):
    return statistics.mean(values) if values else None


def write_csv(path, rows):
    if rows:
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def summarize():
    repeated, selected, daily, missing, excluded = [], [], [], [], []
    for subject in HISTORY:
        days, _, future = partitions(subject)
        for day_index, day in enumerate(future, HISTORY[subject] + 1):
            if not all(days[day][split] for split in ('train', 'val', 'test')):
                excluded.append(day)
                continue
            grouped = {method: [] for method in METHODS}
            for seed in SEEDS:
                day_dir = RUN / 'calibration' / subject / str(seed) / day
                results = {}
                for method in METHODS:
                    path = day_dir / method / 'metrics.json'
                    if path.is_file():
                        results[method] = read_json(path)
                    else:
                        missing.append(str(path.relative_to(RUN)))
                if 'A0' not in results:
                    continue
                baseline = results['A0']['test']['per']
                for method, result in results.items():
                    test = result['test']
                    row = {'subject': subject, 'day': day, 'day_index': day_index, 'seed': seed, 'method': method,
                           'train_per': result['train']['per'], 'val_per': result['val']['per'], 'test_per': test['per'],
                           'gain_pp': baseline - test['per'], 'insertion': test['insertion'], 'deletion': test['deletion'],
                           'substitution': test['substitution'], 'reference_tokens': test['reference_tokens'],
                           'ctc_infeasible': test['ctc_infeasible'], 'parameter_count': result['parameter_count'],
                           'calibration_seconds': result['calibration_seconds'], 'total_seconds': result['total_seconds']}
                    repeated.append(row)
                    grouped[method].append(row)
                if all(method in results for method in INTERVENTIONS):
                    choices = ('A0',) + INTERVENTIONS
                    winner = min(choices, key=lambda method: (results[method]['val']['per'], choices.index(method)))
                    selected.append({'subject': subject, 'day': day, 'seed': seed, 'winner': winner,
                                     'winner_val_per': results[winner]['val']['per'],
                                     'winner_test_per': results[winner]['test']['per'],
                                     'winner_test_gain_pp': baseline - results[winner]['test']['per']})
            for method, rows in grouped.items():
                if not rows:
                    continue
                gains = [row['gain_pp'] for row in rows]
                daily.append({'subject': subject, 'day': day, 'day_index': day_index, 'method': method,
                              'seeds': len(rows), 'mean_test_per': mean([row['test_per'] for row in rows]),
                              'mean_gain_pp': mean(gains), 'seed_sd_gain_pp': statistics.stdev(gains) if len(gains) > 1 else None})
    output = RUN / 'summary'
    output.mkdir(exist_ok=True)
    write_csv(output / 'all_runs.csv', repeated)
    write_csv(output / 'daily_gains.csv', daily)
    write_csv(output / 'validation_selected.csv', selected)
    write_json(output / 'status.json', {'complete': not missing, 'completed_runs': len(repeated),
                                        'expected_runs': len(repeated) + len(missing),
                                        'excluded_days': excluded, 'missing': missing})
    return len(repeated), len(missing)


def queue_running(target):
    pid_path = RUN / 'logs' / f'calibration_{target}.pid'
    if not pid_path.is_file():
        return False
    pid = int(pid_path.read_text().strip())
    info = Path(f'/proc/{pid}/stat')
    try:
        return info.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


if __name__ == '__main__':
    while True:
        complete, pending = summarize()
        if pending == 0 or not any(queue_running(subject) for subject in HISTORY):
            complete, pending = summarize()
            print(f'Completed {complete}, pending {pending}', flush=True)
            raise SystemExit(int(pending > 0))
        time.sleep(60)
