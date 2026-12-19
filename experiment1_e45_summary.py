import statistics
import time

from experiment1_base import write_json
from experiment1_e3 import OUTPUT as E3_OUTPUT, cases
from experiment1_e3_summary import worker_running
from experiment1_e45 import INTERVENTIONS, OUTPUT, STRATEGIES
from experiment1_summary import read_json, write_csv


def summarize():
    rows, paired = [], []
    expected = 0
    pending_controls = 0
    for subject, seed, day, _ in cases():
        supports = {}
        for method in ('continue_B2', *INTERVENTIONS):
            path = E3_OUTPUT / 'runs' / subject / str(seed) / day / method / 'metrics.json'
            if path.is_file():
                supports[method] = read_json(path)
        for strategy in STRATEGIES:
            for method in INTERVENTIONS:
                expected += 1
                path = OUTPUT / 'runs' / subject / str(seed) / day / strategy / method / 'metrics.json'
                if not path.is_file():
                    continue
                result = read_json(path)
                test_per = result['test']['per']
                row = {'subject': subject, 'day': day, 'seed': seed, 'strategy': strategy, 'method': method,
                       'test_per': test_per, 'val_per': result['val']['per'],
                       'gain_over_b2_pp': result['b2_test_per'] - test_per,
                       'optimizer_steps': result['optimizer_steps'], 'selected_steps': result['selected_steps'],
                       'gain_over_continuation_pp': None, 'gain_over_e3_pp': None, 'seconds': result['seconds']}
                if 'continue_B2' in supports and method in supports:
                    for control in (supports['continue_B2'], supports[method]):
                        if control['stage1_epoch'] != result['b2_selected_epoch']:
                            raise ValueError(f'Mismatched B2 checkpoint for {subject} {day} seed {seed}')
                        full_epochs = result['b2_trained_epochs'] + control['stage2_epochs']
                        full_steps = control['stage2_steps'] * full_epochs // control['stage2_epochs']
                        if full_steps != result['optimizer_steps']:
                            raise ValueError(f'Unequal budgets for {subject} {day} seed {seed} {strategy} {method}')
                    row['gain_over_continuation_pp'] = supports['continue_B2']['test']['per'] - test_per
                    row['gain_over_e3_pp'] = supports[method]['test']['per'] - test_per
                    paired.append(row)
                else:
                    pending_controls += 1
                rows.append(row)
    output = OUTPUT / 'summary'
    output.mkdir(exist_ok=True)
    write_csv(output / 'all_runs.csv', rows)
    means = []
    for subject in ('t12', 't15'):
        for strategy in STRATEGIES:
            for method in INTERVENTIONS:
                group = [row for row in paired if (row['subject'], row['strategy'], row['method']) == (subject, strategy, method)]
                if group:
                    columns = ('test_per', 'gain_over_b2_pp', 'gain_over_continuation_pp', 'gain_over_e3_pp')
                    means.append({'subject': subject, 'strategy': strategy, 'method': method, 'pairs': len(group),
                                  **{column: statistics.mean(row[column] for row in group) for column in columns}})
    write_csv(output / 'subject_means.csv', means)
    status = {'completed': len(rows), 'expected': expected, 'pending_controls': pending_controls,
              'complete': len(rows) == expected and pending_controls == 0}
    write_json(output / 'status.json', status)
    return status


if __name__ == '__main__':
    previous = None
    while True:
        status = summarize()
        if status != previous:
            print(status, flush=True)
            previous = status
        if status['complete']:
            break
        workers = list((OUTPUT / 'logs').glob('worker_*.pid'))
        if status['completed'] == status['expected']:
            workers = list((E3_OUTPUT / 'logs').glob('worker_*.pid'))
        if not any(worker_running(path) for path in workers):
            raise SystemExit(int(not summarize()['complete']))
        time.sleep(60)
