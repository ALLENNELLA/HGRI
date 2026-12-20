from experiment1_base import run_epoch


def evaluate(adapter, intervention, examples):
    device = next(adapter.parameters()).device
    scores, _ = run_epoch(adapter.eval(), examples, device, 1, intervention=intervention)
    if scores['ctc'] is None:
        raise ValueError('No CTC-feasible validation trials')
    return scores


def improved(baseline, candidate):
    return (candidate['per'] < baseline['per']
            and candidate['ctc_infeasible'] <= baseline['ctc_infeasible'])
