"""Stage shared, SHA-verified replay inputs. Offline unless --weights is requested."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'archive' / 'results'
ARCHIVE = {
    'records.zip': '0a8c640f08fca9cb56df2ef5cdd57a02082c8dfb6c22d3e8bffd6bdf6caa32fc',
    'full_events.json': '170f59daf9fdc6973ac75afc834a78ae6ac68e3a4a420084271bcb63db507fe2',
}
WEIGHT = '85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324'
URL = ('https://huggingface.co/ayumurephael/MR-TRACE-19k/resolve/'
       'cff2bb61be856053e5ef4a25f643ea2dd8b5c0e8/MR-TRACE-19k.pt')


def check(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch for {path.name}: {actual}')


def install(path, expected, source):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            candidate = Path(tmp) / path.name
            with source() as reader, candidate.open('xb') as writer:
                shutil.copyfileobj(reader, writer)
            check(candidate, expected)
            if not path.exists():
                os.replace(candidate, path)
    check(path, expected)
    print('verified', path.name, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='Folder with records.zip and full_events.json')
    parser.add_argument('--weights', action='store_true', help='Also fetch the published export if absent')
    args = parser.parse_args()
    candidates = [args.archive] if args.archive else [
        RESULTS, *(parent / 'rca' / 'results' for parent in ROOT.parents[:3])
    ]
    folder = next((d for d in candidates if all((d / k).is_file() for k in ARCHIVE)), None)
    if folder is None:
        parser.error('Provide --archive pointing to the existing rca/results directory in this repository.')
    for name, expected in ARCHIVE.items():
        check(folder / name, expected)
        install(RESULTS / name, expected, lambda: (folder / name).open('rb'))
    if args.weights:
        install(ROOT / 'weights' / 'MR-TRACE-19k.pt', WEIGHT,
                lambda: urllib.request.urlopen(URL, timeout=120))


if __name__ == '__main__':
    main()
