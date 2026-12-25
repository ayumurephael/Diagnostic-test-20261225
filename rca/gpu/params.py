"""Replay the four locked panels with local observations and a verified MR-TRACE checkpoint."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = Path(os.environ["RCA_REPLAY_DIR"]).resolve()
P = Path(os.environ["RCA_DATA"]).resolve()
C = Path(os.environ["MR_TRACE_WEIGHTS"]).resolve()
# 'sha' identifies the training run used by the archival score reader. Also
# record the actual input package for a replay with the public tensor export.
H = "6e116cb902824c4c19d9a26b31cf97ffa23410dea458f300c281cac318e9ccd9"
PUBLIC = "85345840f028b3f69b71c7d76c20a6371bf96e2a52eed863c62e785046783324"
PANELS = (
    ("msds-direct-service-logs", 29, "713ba3cec4e178f8e2326608a28ce3a3f9ffa152100dea268c62189ae2369a18"),
    ("swat-thuml", 35, "cc82cad5964af62bcfd28ec6d7c8c9a4ebf088bf834d1eceece5f226f1f58854"),
    ("wadi-a2", 11, "3845e5e45e8e6db5c3c59c432c3023726184970ec71daf47e6d3834450fc8024"),
    ("msds", 577, "a89c67a501819076304e47355494d4c72d2acf378275fef76da881b3d3bd6efc"),
)


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while buf := handle.read(4 << 20):
            digest.update(buf)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def check_weights():
    actual = sha(C)
    if actual not in (H, PUBLIC):
        raise ValueError("Unknown MR-TRACE checkpoint or incompatible training run")
    return actual


@contextmanager
def claim(path):
    """One worker at a time, with automatic unlock on process exit (Linux)."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def emit(path, content):
    path = R / path
    if not path.resolve().is_relative_to(R):
        raise ValueError("Output outside replay directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        if path.suffix == ".npz":
            np.savez_compressed(handle, **content)
        else:
            handle.write(json.dumps(content, ensure_ascii=False, allow_nan=False).encode())
    os.replace(handle.name, path)


def roster():
    with zipfile.ZipFile(ROOT / "results" / "records.zip") as data:
        records = json.loads(data.read("meta.json"))
    assert len(records) == 652
    for i, (panel, count, _) in enumerate(PANELS):
        rows = sorted((e for e in records if e["i"] == i), key=lambda e: e["j"])
        assert [e["j"] for e in rows] == list(range(count))
        assert all(e["s"] == panel and len(e["scores"]) == len(e["candidates"]) for e in rows)
        yield i, panel, rows


def panels():
    """Inputs are already prepared arrays; no labels are supplied to inference."""
    for i, name, rows in roster():
        ledger = P / "protocols" / "real" / (name + ".json")
        if sha(ledger) != PANELS[i][2]:
            raise ValueError(f"Unexpected protocol file for {name}")
        (record,) = read(ledger)
        source = P / "data" / "benchmarks" / record["file"]
        if sha(source) != record["sha256"]:
            raise ValueError(f"Unexpected observation file for {name}")
        with np.load(source, allow_pickle=False) as f:
            x, t, ref = f["x"], f["time"], f["reference"]
            assert f["columns"].tolist() == record["columns"]
        assert all(e["candidates"] == record["columns"] and
                   0 < e["start"] < e["stop"] <= len(x) for e in rows)
        yield i, name, x, t, ref, rows


if not __debug__:
    raise RuntimeError("Replay requires Python assertions enabled")
if R.is_relative_to(ROOT):
    raise ValueError("Choose an external RCA_REPLAY_DIR to keep the release intact")
if __name__ == "__main__":
    from history import offsets, views
    actual = check_weights()
    receipt = {"training_sha256": H, "weights_sha256": actual, "panels": PANELS}
    receipt_path = R / "input.json"
    if receipt_path.is_file() and read(receipt_path)["weights_sha256"] != actual:
        raise ValueError("Use another replay directory for a different weight package")
    emit(receipt_path, receipt)
    result = {}
    for i, source, x, t, ref, rows in panels():
        for j, event in enumerate(rows):
            a, b = event["start"], event["stop"]
            result[f"{i}_{j}"] = offsets(x, a, b) if i < 3 else {
                "center": {k: v.tolist() for k, v in views(x, a, b).items()}
            }
        print(source, len(rows), "events")
    emit("history.json", result)
