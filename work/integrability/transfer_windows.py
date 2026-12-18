"""Second Shakespeare transfer panel. No model or response tables are read.

Run python -B work/integrability/transfer_windows.py from the project root.
Offsets count Unicode characters from zero, before dropping the first word.
"""
import hashlib

import numpy as np

import windows


def additional(n=128):
    """Return n disjoint Shakespeare token windows and their source offsets.

    The exclusions cover 256 + 384 TinyStories prefixes, the initial 64
    Shakespeare intervals and the subsequent 96 stratified intervals.
    """
    name = "lm_data/input.txt"
    text = windows._checked(windows.WORK/name, windows.ASSETS[name][0]).read_text("utf8")
    if not isinstance(n, (int, np.integer)) or not 1 <= n <= len(text)//256:
        raise ValueError("Invalid number of 256-character windows")
    _, vocab_name, size, *_ = windows.WINDOWS[1]
    vocab = windows._checked(windows.WORK/vocab_name, windows.ASSETS[vocab_name][0])
    encode, dot = windows.tokenizer(vocab, size)
    source = windows._checked(windows.WORK/windows.TINY, windows.ASSETS[windows.TINY][0])
    _, _, prefixes = windows._stories(source, vocab, encode, dot)
    plays, offsets = windows._plays(encode, prefixes)

    def tokens(start):
        return encode(text[start:start+256].split(maxsplit=1)[1])[1:25]

    previous = np.linspace(0, len(text)-256, 64, dtype=int)
    excluded = np.concatenate((previous, offsets))
    prefixes.update(tuple(tokens(k)[:23]) for k in previous)
    prefixes.update(tuple(row[:23]) for row in plays)
    rows, starts = [], []
    edges = np.linspace(0, len(text), n+1, dtype=int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        # As in windows._plays, search forward from each stratum's midpoint.
        for start in range((lo+hi)//2-128, hi-255, 256):
            if np.any(np.abs(excluded-start) < 256):
                continue
            row = tokens(start)
            key = tuple(row[:23])
            if len(row) == 24 and key not in prefixes:
                rows.append(row)
                starts.append(start)
                prefixes.add(key)
                break
        else:
            raise ValueError(f"No unused Shakespeare interval in [{lo}, {hi})")
    return np.asarray(rows, dtype=np.int64), np.asarray(starts, dtype=np.int64)


if __name__ == "__main__":
    matrix, offsets = additional()
    for label, vector in (("plays", matrix), ("offsets", offsets)):
        digest = hashlib.sha256(vector.astype("<i8").tobytes()).hexdigest()
        print(label, vector.shape, digest)
