"""Reproduce the original split and reserve disjoint calibration and test prefixes."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
# shared/data.py temporarily adds routing/ for gpt2.py and head.py. Restore
# the search order BEFORE importing local modules (shared also has check.py).
_original_path = sys.path.copy()
try:
    sys.path.insert(0, str(HERE.parent / "shared"))
    import data
    sys.path.insert(0, str(HERE.parent / "shared"))
    import basis
finally:
    sys.path[:] = _original_path

N, M, T = data.N, data.M, data.T
CAL = 256
START = N + M + CAL
TASKS = ("subj", "emotion", "amazon_counterfactual_en")
CACHE = HERE / "_cache"


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read_samples():
    """Only token ids and numerics in the local cache. No pickle."""
    CACHE.mkdir(exist_ok=True)
    file = CACHE / "samples-v1.npz"
    if not file.exists():
        build_samples(file)
    result = {}
    seen = set()
    with np.load(file, allow_pickle=False) as z:
        for task in TASKS:
            ids, lengths, labels = (z[task + k] for k in ("_ids", "_lengths", "_y"))
            meta = json.loads(str(z[task + "_meta"].item()))
            assert meta["revision"] == data.REVS[task]
            assert meta["tokenizer"] == data.TOKEN_SHA
            assert meta["digest"] == digest(ids, lengths, labels)
            assert ids.shape == (START + 2*T, 48)
            assert np.all((lengths > 1) & (lengths <= 48))
            assert np.all(ids[np.arange(len(ids)), lengths-1] == 50256)
            assert set(labels[:N]) == set(labels)
            for x, length in zip(ids, lengths):
                key = x[:length].tobytes()
                assert key not in seen
                seen.add(key)
            result[task] = (ids, lengths, labels, meta)
    return result


def build_samples(file):
    # Keep only three train sources during the original, pinned sampling pass.
    saved, original = {}, data.source

    def remember(task, split):
        rows, sha = original(task, split)
        if split == "train" and task in TASKS:
            saved[task] = rows
        return rows, sha

    data.source = remember
    try:
        old = data.prepare()
    finally:
        data.source = original
    tok = data.Tokenizer.from_file(data.get("tokenizer.json", 4000000, data.TOKEN_SHA))
    seen = {s for d in old.values() for s in d["ids"]}
    output = {}
    for i, task in enumerate(TASKS):
        d, rows = old[task], saved[task]
        assert len(d["ids"]) == N + M + T
        # data.prepare numbers sorted strings. Verify train covered every class.
        classes = sorted({str(r["label"]) for r in rows if str(r["label"]) != "-1"})
        assert set(d["y"][:N]) == set(range(len(classes)))
        label_map = {name: j for j, name in enumerate(classes)}
        extra = []
        order = np.random.default_rng(60019 + i).permutation(len(rows))
        for j in order:
            row = rows[j]
            label = str(row["label"])
            if not row["text"].strip() or label == "-1":
                continue
            ids = tuple(tok.encode(row["text"], add_special_tokens=False).ids[:47]) + (50256,)
            if len(ids) > 1 and ids not in seen and len(extra) < CAL + T:
                seen.add(ids)
                extra.append((ids, label, int(j)))
            if len(extra) == CAL + T:
                break
        assert len(extra) == CAL + T
        seq = d["ids"][:N+M] + [e[0] for e in extra] + d["ids"][N+M:]
        y = np.r_[d["y"][:N+M], [label_map[e[1]] for e in extra], d["y"][N+M:]].astype("int64")
        ids = np.zeros((len(seq), 48), dtype="int64")
        lengths = np.asarray(list(map(len, seq)), dtype="int64")
        for j, s in enumerate(seq):
            ids[j, :len(s)] = s
        meta = dict(revision=data.REVS[task], tokenizer=data.TOKEN_SHA,
                    original_source_sha=d["meta"]["source_sha"],
                    original_index_sha=d["meta"]["index_sha"],
                    extra_index_sha=digest(np.array([e[2] for e in extra], dtype="<i8")),
                    classes=sorted(label_map), digest=digest(ids, lengths, y),
                    split_sizes=[N, M, CAL, T, T])
        output.update({task+"_ids": ids, task+"_lengths": lengths,
                       task+"_y": y, task+"_meta": json.dumps(meta)})
    tmp = file.with_suffix(".tmp.npz")
    np.savez(tmp, **output)
    tmp.replace(file)
