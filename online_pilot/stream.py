"""Chronological, labelled prompt streams. Split labels only track provenance."""
from collections import defaultdict

import h5py
import scipy.io

from experiment1_base import normalize, trial_id
from experiment1_extension import load_subject
from toolbox import Reference, describe


def identity(subject, row):
    return row['id'] if subject == 't17' else trial_id(row)


def ordered(subject, records):
    by_file = defaultdict(list)
    for row in records:
        by_file[row.get('path')].append(row)
    pairs = []
    for path, group in by_file.items():
        if subject == 't12':
            blocks = scipy.io.loadmat(path, variable_names=['blockIdx'])['blockIdx'].ravel()
            for row in group:
                i = row['index']
                pairs.append(((int(blocks[i]), int(i)), row))
        elif subject == 't15':
            with h5py.File(path, 'r') as source:
                for row in group:
                    attrs = source[row['key']].attrs
                    pairs.append(((int(attrs['block_num']), int(attrs['trial_num'])), row))
        elif subject == 't17':
            for row in group:
                pairs.append(((int(row['block']), int(row['trial_order'])), row))
        else:
            raise ValueError(subject)
    if not pairs or len({k for k, _ in pairs}) != len(pairs):
        raise ValueError('Missing or ambiguous trial order')
    if len({identity(subject, r) for _, r in pairs}) != len(pairs):
        raise ValueError('Duplicate trial ID')
    return sorted(pairs, key=lambda p: p[0])


def materialize(subject, pairs, stats):
    examples = load_subject(subject, [r for _, r in pairs])
    normalize(examples, *stats)
    indexed = {example[2]: example for example in examples}
    if len(indexed) != len(pairs):
        raise ValueError('Trial count changed during loading')
    return [indexed[identity(subject, row)] for _, row in pairs]


def day_stream(subject, splits, stats):
    pairs = ordered(subject, [dict(r, source_partition=s) for s in ('train', 'val', 'test')
                              for r in splits[s]])
    metadata = [dict(block=k[0], within_block_key=k[1], partition=r['source_partition'])
                for k, r in pairs]
    return materialize(subject, pairs, stats), metadata


def history_reference(subject, days, history, stats):
    # One equally weighted 10-trial window per history day, for diagnostics only.
    descriptions = {}
    for date in history:
        window = ordered(subject, days[date]['train'])[:10]
        if len(window) != 10:
            raise ValueError(f'Not enough training trials on {date}')
        descriptions[date] = describe(materialize(subject, window, stats))
    return Reference(descriptions)
