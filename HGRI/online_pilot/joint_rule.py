"""Deterministic online policy. No data, training, or model imports."""
from itertools import combinations

ORDER = ('T2', 'A4', 'A5', 'S3', 'B2')
SWITCH = ('A5', 'S3', 'T2', 'B2')
PRIMARY = ('t12_h15', 't15_h15', 't15_h30')


def ordered(actions):
    return tuple(k for k in ORDER if k in actions)


def label(actions):
    return '+'.join(ordered(actions)) or 'A0'


def matrix():
    plans = {}
    for size in range(5):
        for names in combinations(SWITCH, size):
            plans[label(names)] = (ordered(names), 3)
    plans.update(A4=(('A4',), 3), B2x6=(('B2',), 6), RULE=(('B2',), 3))
    plans['A4+B2'] = (('A4', 'B2'), 3)
    assert len(plans) == 20
    return plans


def propose(current, after):
    assert after >= 10 and after % 10 == 0
    key = SWITCH[(after // 10 - 1) % len(SWITCH)]
    return ordered(set(current) ^ {key})


def confirm(trial_errors, incumbent_errors):
    # Both counts are over the exact same newly labelled sentences.
    return 'keep' if trial_errors < incumbent_errors else 'rollback'


def check():
    assert confirm(7, 8) == 'keep'
    assert confirm(7, 7) == confirm(8, 7) == 'rollback'
    for name, (actions, _) in matrix().items():
        if name in ('A4','A4+B2','RULE','B2x6'):
            continue
        for t in (10,20,30,40):
            new = propose(actions, t)
            assert label(new) in matrix() and len(set(new)^set(actions)) == 1
            assert propose(new,t) == actions


if __name__ == '__main__':
    check()
    print('OK',len(matrix()))
