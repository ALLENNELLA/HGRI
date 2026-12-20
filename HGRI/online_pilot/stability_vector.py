"""Read signed shifts from the experiment 3 archive using a vector_index.csv row."""
import argparse
from pathlib import Path
import numpy as np
from stability_analysis import ROOT, KEYS, read


def shift(file, row, feature):
    """For checkpoints.npz, row is 3 * checkpoint index + probe index (both zero based)."""
    path = ROOT / Path(str(file).replace(chr(92), '/'))
    with np.load(path) as target, np.load(path.parent.parent / 'history.npz') as ref:
        x = target[KEYS[feature]][row].astype(float)
        h = ref[KEYS[feature]].astype(float)
    if feature == 'D04':
        # The basis itself is sign/rotation ambiguous. Compare projectors.
        return (x @ x.T - np.einsum('ncr,ndr->cd', h, h) / len(h)) / 4
    return x - h.mean(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario')
    parser.add_argument('day')
    parser.add_argument('row', type=int)
    parser.add_argument('feature', choices=KEYS)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    rows = [v for v in read(ROOT / 'vector_index.csv') if v['scenario'] == args.scenario
            and v['day'] == args.day and int(v['row']) == args.row]
    if len(rows) != 1:
        parser.error('Check scenario, day and row in vector_index.csv')
    v = rows[0]
    delta = shift(v['file'], args.row, args.feature)
    print(v['kind'], v['start'], v['end'], delta.shape, np.linalg.norm(delta))
    if args.save:
        np.save(args.save, delta)
