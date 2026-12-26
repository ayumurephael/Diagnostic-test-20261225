"""Audit an independent replay. Never modify scores, ranks, cached tensors or references."""
import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from replay import VIEWS, assess, truth, event_vectors, load_pack

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def check_row(event, row, scores, saved):
    labels, order = truth(event)
    top = saved['top'][row].astype(int)
    assert len(set(top)) == 3 and top.min() >= 0 and top.max() < len(scores)
    target = scores[labels].max()
    descending = np.sort(scores)[::-1]
    rank = int(saved['pos'][row])
    ties = int(saved['ties'][row])
    assert 1 <= rank <= len(scores) and 1 <= ties <= len(scores)
    expected = np.array([1 / rank, int(rank == 1), labels[top].sum() / labels.sum()])
    np.testing.assert_array_equal(saved['scores'][row], expected)
    assert rank > 3 or np.flatnonzero(labels[top])[0] + 1 == rank
    assert rank <= 3 or not labels[top].any()
    # Compare the original choices to the current score at each asserted rank.
    gaps = [abs(target - descending[rank - 1]), descending[0] - descending[ties - 1],
            *abs(scores[top] - descending[:3])]
    bound = 32 * np.finfo(np.float64).eps * max(1., np.abs(scores).max())
    if max(gaps) > bound:
        raise AssertionError(f'Replay discrepancy exceeds roundoff bound: {row}, {max(gaps)} > {bound}')
    return max(gaps), bound


def audit(out, allow_ties):
    old = load(ROOT / 'previous/runs/events.npz')
    new = load(out / 'events.npz')
    assert sorted(new) == sorted(old)
    for field in ('names', 'cases'):
        np.testing.assert_array_equal(new[field], old[field])
    fields = ('scores', 'top', 'pos', 'ties')
    changed = np.zeros(old['pos'].shape, bool)
    for field in fields:
        assert new[field].shape == old[field].shape
        diff = new[field] != old[field]
        changed |= diff.any(-1) if diff.ndim == 3 else diff
    if not changed.any():
        print('Exact match with previous 4674 configuration arrays')
        return
    rows = []
    with zipfile.ZipFile(ROOT / 'archive/results/records.zip') as z:
        events = [e for e in json.loads(z.read('meta.json')) if e['i'] < 3]
        for i in np.flatnonzero(changed.any(1)):
            e = events[i]
            tag = f"{e['i']}-{e['j']:03d}"
            panels = {v: load_pack(z, f'{tag}-{v}.npz') for v in VIEWS}
            tensors = event_vectors(panels, e['start'])
            for j in np.flatnonzero(changed[i]):
                rule = old['names'][j]
                score = tensors[rule]
                for field, arr in zip(fields, assess(score[None, :], *truth(e)), strict=True):
                    np.testing.assert_array_equal(arr[0], new[field][i,j])
                gap, limit = check_row(e, (i, j), score, old)
                rows.append([tag, e['event'], rule, old['pos'][i,j], new['pos'][i,j],
                             old['top'][i,j].tolist(), new['top'][i,j].tolist(),
                             old['ties'][i,j], new['ties'][i,j], gap, limit])
    path = out / 'tie_audit.csv'
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['uid','event','rule','stored_rank','replayed_rank','stored_top3','replayed_top3',
                    'stored_first_ties','replayed_first_ties','max_score_gap','roundoff_bound'])
        w.writerows(rows)
    print(f'WARNING: not bit-identical. {len(rows)} event-rule differences consistent with ties; see {path}.')
    if not allow_ties:
        raise AssertionError('Strict historical comparison failed. No original files have been changed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--audit-ties', action='store_true')
    a = parser.parse_args()
    if not __debug__:
        parser.error('Use Python without -O')
    audit(a.out, a.audit_ties)
