"""Disjoint 32k-tokenizer panels. No network access or file writes.

Run python -B work/integrability/windows.py from the repository root.
The default source is the complete hash-pinned TinyStories validation file.
For a development prefix pass both --prefix-path and --prefix-sha256.
Only stories terminated by a delimiter are eligible in either case.
"""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK.parent))
from prepare_data import ASSETS, TEXT_HASH, TINY, WINDOWS, context_bytes, subset, tokenizer


def _checked(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {digest}")
    return path


def _stories(path, vocab, encode, dot):
    raw = path.read_text(encoding="utf-8")
    if hashlib.sha256(subset(raw)).hexdigest() != TEXT_HASH:
        raise ValueError("The first 256 complete stories differ from the original panel")
    parts = raw.split("<|endoftext|>")[1:-1]  # ignore partial first and last text
    seen = {s.strip() for s in parts[:256]}
    _, _, size, prefix, old_name, old_hash = WINDOWS[1]
    old = WORK / old_name
    if old.exists():
        legacy = np.load(_checked(old, old_hash), allow_pickle=False)
    else:
        data = context_bytes((s.strip() for s in parts[:256]), vocab, size, prefix)
        if hashlib.sha256(data).hexdigest() != old_hash:
            raise ValueError("Original window reconstruction failed")
        legacy = np.load(io.BytesIO(data), allow_pickle=False)
    # Equal 23-token prefixes also exclude equal 24-token windows.
    prefixes = {tuple(row[:23]) for row in legacy}
    rows, numbers = [], []
    for number, item in enumerate(parts[256:], start=257):
        story = item.strip()
        if not story or story in seen:
            continue
        seen.add(story)
        ids = encode(story[:prefix])
        if dot not in ids[23:-2]:
            continue
        end = ids.index(dot, 23, len(ids)-2)
        row = ids[end-23:end+1]
        key = tuple(row[:23])
        if key in prefixes:
            continue
        prefixes.add(key)
        rows.append(row)
        numbers.append(number)
        if len(rows) == 384:
            break
    if len(rows) != 384:
        raise ValueError(f"Only {len(rows)} new stories, need a longer verified source")
    return np.asarray(rows, dtype=np.int64), np.asarray(numbers, dtype=np.int64), prefixes


def _plays(encode, prefixes):
    name = "lm_data/input.txt"
    text = _checked(WORK / name, ASSETS[name][0]).read_text(encoding="utf-8")
    previous = np.linspace(0, len(text)-256, 64, dtype=int)
    def tokens(start):
        piece = text[start:start+256].split(maxsplit=1)[1]
        return encode(piece)[1:25]
    prefixes = prefixes | {tuple(tokens(start)[:23]) for start in previous}
    rows, offsets = [], []
    # One 256-character source interval per stratum, starting near its midpoint.
    edges = np.linspace(0, len(text), 97, dtype=int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        for start in range((lo+hi)//2-128, hi-255, 256):
            if np.any(np.abs(previous-start) < 256):
                continue
            row = tokens(start)
            key = tuple(row[:23])
            if len(row) == 24 and key not in prefixes:
                rows.append(row)
                offsets.append(start)
                prefixes.add(key)
                break
        else:
            raise ValueError("No unused Shakespeare window in this stratum")
    return np.asarray(rows, dtype=np.int64), np.asarray(offsets, dtype=np.int64)


def panels_with_sources(prefix_path=None, prefix_sha256=None):
    """Return full windows and source indices, keyed by 'stories' and 'plays'.

    Story numbers start at 1 for the first complete story. Play offsets start
    at 0 and count Unicode characters at the start of the 256-character slice.
    """
    if (prefix_path is None) != (prefix_sha256 is None):
        raise ValueError("Supply both prefix_path and prefix_sha256 or neither")
    source = (_checked(WORK / TINY, ASSETS[TINY][0]) if prefix_path is None
              else _checked(Path(prefix_path), prefix_sha256))
    _, name, size, *_ = WINDOWS[1]
    vocab = _checked(WORK / name, ASSETS[name][0])
    encode, dot = tokenizer(vocab, size)
    stories, numbers, prefixes = _stories(source, vocab, encode, dot)
    plays, offsets = _plays(encode, prefixes)
    return (dict(stories=stories, plays=plays), dict(stories=numbers, plays=offsets))


def panels(prefix_path=None, prefix_sha256=None):
    """Return {'stories': [384, 24], 'plays': [96, 24]} before period trimming."""
    return panels_with_sources(prefix_path, prefix_sha256)[0]


def window(data, domain, i):
    """Use the zero-based row index before splitting into train and test."""
    return data[domain][i, :23 if domain == "stories" and i%2 else 24]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-path", type=Path)
    parser.add_argument("--prefix-sha256")
    args = parser.parse_args()
    inputs, indices = panels_with_sources(args.prefix_path, args.prefix_sha256)
    for domain, matrix in inputs.items():
        digest = hashlib.sha256(matrix.astype("<i8").tobytes()).hexdigest()
        source = indices[domain]
        print(domain, matrix.shape, "source range", source[0], source[-1], digest)
