"""Read-only comparison against the published tensors, including every event and top-3."""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np

from app.collect import packs
from app.experiment import ROOT, uid, roster, grid, vectors, evaluate
from app.plan import select

ARMS = ('pair', 'polarity', 'pair_noATF', 'polarity_noATF')


def verify(job, group, folder, events):
    rules = grid(group, job.window in ('base', 'pastOnly'))
    names = ['/'.join([job.name, *row]) for row in rules]
    src = folder / 'scores' / group / job.name / 'events.npz'
    with np.load(src, allow_pickle=False) as archive:
        saved = dict(archive)
    np.testing.assert_array_equal(saved['events'], [uid(e) for e in events])
    np.testing.assert_array_equal(saved['keys'], names)
    for i, (event, pack, z) in enumerate(packs(folder / 'cache', job, events)):
        offset = int(pack['anchor'] - pack['bounds'][0, 0])
        # The readout does not see the target names. Only evaluation uses them.
        actual = evaluate(vectors(z, offset, rules), event)
        for field, value in zip(('scores', 'top', 'rank', 'ties', 'expected_hit_random_tie'), actual, strict=True):
            np.testing.assert_array_equal(value, saved[field][i], err_msg=f'{group}/{job.name}/{uid(event)}/{field}')
    count = len(events) * len(rules)
    print('PASS', group, job.name, len(rules), 'rules,', count, 'event-rule pairs', flush=True)
    return count


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--local', type=Path, default=Path(os.environ.get('RCA_LOCAL_ROOT', ROOT / 'local')))
    p.add_argument('--grid', choices=('pilot', 'locked', 'wide', 'deep'), default='pilot')
    p.add_argument('--jobs', default='polarity', help='Names or stages, comma-separated. all selects all published jobs for this grid.')
    a = p.parse_args()
    if not __debug__:
        sys.exit('Use Python without -O.')
    jobs = select(','.join(ARMS) if a.grid != 'pilot' and a.jobs == 'all' else a.jobs)
    if a.grid != 'pilot' and any(job.name not in ARMS for job in jobs):
        p.error('The three extended grids only cover ' + ', '.join(ARMS))
    events = roster()
    total = sum(verify(job, a.grid, a.local.resolve(), events) for job in jobs)
    print('Verified', len(jobs), 'jobs and', total, 'event-rule pairs')


if __name__ == '__main__':
    main()
