"""Pinned public inputs for the offline MR-TRACE score replay."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path
import time
import types
from urllib.request import urlopen

import numpy as np
from sklearn.preprocessing import MinMaxScaler

ROOT = "https://raw.githubusercontent.com/ayumurephael/"
GW = ROOT+"EXP_GW_SRSA_261218/a597b8795198be56f45f5caa283da026ca97c5e0/results/"
EXP = ROOT+"EXP_SRSA_20261221/ff5509a923b549c5ef1daa47379d0495746d8f2e/experiments/"
SR = ROOT+"Experiment_SRSA_multi-scale-12-11-/4c154bc9b4b6c8584253d9765af5f3b734a97f42/reference/evidence/"
MR = ROOT+"Multi-resolution-TRACE/72e0d4cf4f1eb9121a50fea46529e33a5986919f/shifted_attention/evaluation/"
# Text checksums use LF line endings with one final newline. XZ hashes are
# verified on the compressed bytes and after undoing the byte shuffle.
FILES = {
    "index.json": (GW+"logits/index.json", "dbababf2ae582d3e3dfedb402aa1ac8fb6b5a95eede2570143349265be085f2e"),
    "baseline.json": (GW+"tsad/baseline.json", "d3772cb3000c6df416ec6bf8d356389baeb8925b6c16922b9d691a1050b7151a"),
    "events.csv": (SR+"controlled/event_duration_per_event.csv", "c001bf8285cc532109b030b3faba67c4d79e5b3dcd848e3dadb75c730fd39034"),
    "event2.csv": (SR+"views/event-phase-scores.csv", "05d3e17e2dfa57d3e2332ac91d011a231dba56bbd64ac636ae3b70676ed98a14"),
    "audit.csv": (EXP+"previous_audit/width_eva.csv", "9741949a0cb84a1241d3ece9f3980d5e211ac63d88190a3d2571179a81535a6f"),
    "official.csv": (EXP+"Multi_MR-TRACE.csv", "37527c7586e45949a356b17cc4229acd8824154c5b7e5c45dbd7da8abdb11955"),
    "common.csv": (EXP+"results/common.csv", "7086bbd716ac1e8edc8883758d0f0ef5af135e7909e2e0777cf9718ccab9302e"),
    "mr_grid.py": (MR+"_mr_trace_grid.py", "c1beb70d4acd1658eb44f87efc21bce94b0f40db0a41c3303205746ab8f8eaec"),
    "vusgrid.py": (EXP+"vusgrid.py","5f8f5e50af03edd9a4bba70382694b22def930cd4b0e814794635b5d0060f7a8"),
}
D = (1,2,4,8,16,32)
TOL = 1e-10

def require(test, message):
    if not test:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def get(path, url, digest, offline):
    if path.exists():
        data = path.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(path)
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as response:
                    data = response.read()
                break
            except OSError:
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    if path.suffix!='.xz':
        data = data.replace(b'\r\n',b'\n').rstrip(b'\n')+b'\n'
    require(sha(data)==digest, f"SHA-256 mismatch {path}")
    if not path.exists():
        path.write_bytes(data)
    return data

def source(name, verified):
    # Only load the two pinned, SHA-256 verified project modules above.
    module = types.ModuleType(name)
    exec(compile(verified[name], name, 'exec'), module.__dict__)
    return module

def by_file(data):
    return {r['file']:r for r in csv.DictReader(data.decode("utf-8-sig").splitlines())}

def ranges(data, end_key):
    events = {}
    for r in csv.DictReader(data.decode("utf-8-sig").splitlines()):
        events.setdefault(r['file'],set()).add((int(r['start']),int(r[end_key])))
    return events

def level(path, info):
    n = info["rows"]
    lens = [(n+d-1)//d-offset for offset in (0,1) for d in D]
    require(lens==info['lengths'],f"lengths {path}")
    compressed = path.read_bytes()
    require(sha(compressed)==info['encoded_sha256'],f"encoded {path}")
    raw = np.frombuffer(lzma.decompress(compressed),np.uint8).reshape(8,sum(lens)).T.tobytes()
    require(sha(raw)==info['payload_sha256'],f"payload {path}")
    z = np.frombuffer(raw,'<f8')
    require(np.isfinite(z).all(),f"nonfinite {path}")
    return dict(zip((f'z{d}' for d in D),np.split(z[:sum(lens[:6])],np.cumsum(lens[:5]))))

