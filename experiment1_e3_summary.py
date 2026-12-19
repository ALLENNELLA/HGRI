import argparse
import statistics
import time
from pathlib import Path

from experiment1_e3 import METHODS, OUTPUT, cases
from experiment1_summary import read_json, write_csv
from experiment1_base import write_json


def worker_running(pid_file):
    try:
        pid = int(pid_file.read_text().strip())
        stat = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(')', 1)[1].split()[0] != 'Z'


def summarize():
    rows, paired, missing = [], [], []
    expected = 0
    for subject, seed, day, _ in cases():
        expected += len(METHODS)
        case_dir = OUTPUT / 'runs' / subject / str(seed) / day
        results = {}
        for method in METHODS:
            path = case_dir / method / 'metrics.json'
            if not path.is_file():
                missing.append(str(path.relative_to(OUTPUT)))
                continue
            result = read_json(path)
            results[method] = result
            baseline_per = result['baseline_test_per']
            rows.append({'subject': subject, 'day': day, 'seed': seed, 'method': method,
                         'b2_test_per': baseline_per, 'val_per': result['val']['per'],
                         'test_per': result['test']['per'], 'gain_over_b2_pp': baseline_per - result['test']['per'],
                         'stage2_steps': result['stage2_steps'], 'selected_stage2_epoch': result['selected_stage2_epoch'],
                         'seconds': result['seconds']})
        if len(results) != len(METHODS):
            continue
        continuation = results['continue_B2']
        budget = continuation['stage2_steps']
        if any(result['stage2_steps'] != budget for result in results.values()):
            raise ValueError(f'Mismatched budgets for {day} seed {seed}')
        baseline_per = continuation['baseline_test_per']
        continued_per = continuation['test']['per']
        choices = {method: results[method] for method in METHODS[1:]}
        winner = min(choices, key=lambda method: choices[method]['val']['per'])
        chosen = choices[winner]
        if chosen['val']['per'] >= continuation['baseline_val_per']:
            winner, chosen_per = 'B2', baseline_per
        else:
            chosen_per = chosen['test']['per']
        compared = {method: result['test']['per'] for method, result in results.items()}
        compared['validation_selected'] = chosen_per
        for method, test_per in compared.items():
            paired.append({'subject': subject, 'day': day, 'seed': seed, 'method': method,
                           'selected_method': winner if method == 'validation_selected' else method,
                           'test_per': test_per, 'gain_over_b2_pp': baseline_per - test_per,
                           'gain_over_continuation_pp': continued_per - test_per,
                           'gain_over_fixed_s3_pp': results['S3']['test']['per'] - test_per})
    output = OUTPUT / 'summary'
    output.mkdir(exist_ok=True)
    write_csv(output / 'all_runs.csv', rows)
    write_csv(output / 'paired_gains.csv', paired)
    means = []
    for subject in ('t12', 't15'):
        for method in (*METHODS, 'validation_selected'):
            group = [row for row in paired if row['subject'] == subject and row['method'] == method]
            if group:
                columns = ('test_per', 'gain_over_b2_pp', 'gain_over_continuation_pp', 'gain_over_fixed_s3_pp')
                means.append({'subject': subject, 'method': method, 'pairs': len(group),
                              **{column: statistics.mean(row[column] for row in group) for column in columns}})
    write_csv(output / 'subject_means.csv', means)
    write_json(output / 'status.json', {'completed': len(rows), 'expected': expected,
                                        'complete': not missing, 'missing': missing})
    return len(rows), expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        counts = summarize()
        if counts != previous:
            print(f'{counts[0]}/{counts[1]} E3 runs complete', flush=True)
            previous = counts
        if not args.watch or counts[0] == counts[1]:
            break
        if not any(worker_running(path) for path in (OUTPUT / 'logs').glob('worker_*.pid')):
            completed, expected = summarize()
            print(f'{completed}/{expected} E3 runs complete', flush=True)
            raise SystemExit(int(completed != expected))
        time.sleep(60)
