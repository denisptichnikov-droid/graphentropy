"""Fetch only requested, hash-pinned data. No network unless --download is given."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
from urllib.request import Request, urlopen

import numpy as np

WORK = Path(__file__).resolve().parent / "work"
STORIES = "https://huggingface.co/karpathy/tinyllamas/resolve/main/"
SMOL = "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/"
RAW = "https://raw.githubusercontent.com/"
TINY = "lm_data/TinyStoriesV2-GPT4-valid.txt"
TEXTS = "lm_data/stories_validation.jsonl"
TEXT_HASH = "5213e1040428f2043ec704e6e4e3eb3bac69ee67e04774a9db20e8d9b2ef573b"
THE_HASH = "2795435b3a88b5e44e924ac5158d2fe061ec134402596bc6f7e4ea46af4c0b10"
DEFAULT = ("260K", "15M", "42M", "110M", "Smol")
ASSETS = {
    TINY: (
        "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        RAW + "ball-out-of-tune/train-tinystories-and-openwebtext-cs336-assignment1-/"
              "7ad606d2da5cc2695d03a3637932e3ec95414c4c/data/TinyStoriesV2-GPT4-valid.txt",
    ),
    "lm_pretrain/tok512.bin": (
        "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
        STORIES + "stories260K/tok512.bin",
        RAW + "DaveBben/esp32-llm/934dab4d242d259abd88678488ea3b62d4fca601/data/tok512.bin",
    ),
    "lm_pretrain/stories260K.bin": (
        "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
        STORIES + "stories260K/stories260K.bin",
        RAW + "DaveBben/esp32-llm/934dab4d242d259abd88678488ea3b62d4fca601/data/stories260K.bin",
    ),
    "lm15/tokenizer.bin": (
        "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361",
        RAW + "karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin",
        RAW + "treeform/llama2.nim/b6a16604a3e0fa30319fdbd4d51f287ce2e67801/tokenizer.bin",
        "https://api.github.com/repos/treeform/llama2.nim/git/blobs/e6c1b23ec0c18ebfd7162ef838a77d559b7e3316",
    ),
    "lm15/stories15M.bin": (
        "cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a",
        STORIES + "stories15M.bin",
        RAW + "treeform/llama2.nim/b6a16604a3e0fa30319fdbd4d51f287ce2e67801/stories15M.bin",
    ),
    "lm15/stories42M.bin": (
        "9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b",
        STORIES + "stories42M.bin",
    ),
    "lm15/stories110M.bin": (
        "515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24",
        STORIES + "stories110M.bin",
    ),
    "smol/model.safetensors": (
        "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
        SMOL + "model.safetensors",
    ),
    "smol/tokenizer.json": (
        "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        SMOL + "tokenizer.json",
    ),
    "smol/config.json": (
        "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
        SMOL + "config.json",
    ),
    "lm_data/input.txt": (
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
        RAW + "karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt",
    ),
}
WINDOWS = (
    ({"260K"}, "lm_pretrain/tok512.bin", 512, 230, "lm/contexts.npy",
     "e7a3791b6302e92123f2f5072ec7e1c8eecd7b1413ee0fbcdf12566daaf4cb24"),
    ({"15M", "42M", "110M"}, "lm15/tokenizer.bin", 32000, 320, "lm/contexts15.npy",
     "bd447077a29691894066675c6fa37fe33454658c39496e20fefcac22eed9c018"),
)


def verify(path, expected):
    with path.open("rb") as src:
        actual = hashlib.file_digest(src, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
    print(f"OK  {path.name}  {actual}", flush=True)


def asset(root, name, download):
    expected, *urls = ASSETS[name]
    path = root / name
    if path.exists() or not download:
        verify(path, expected)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        print(f"GET {name}  {url}", flush=True)
        headers = {"User-Agent": "graphentropy-data/1"}
        if url.startswith("https://api.github.com/"):
            headers["Accept"] = "application/vnd.github.raw+json"
        # A temporary file beside the target also works under restricted Windows
        # accounts that cannot reopen directories created with mode 0o700.
        tmp = tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False
        )
        candidate = Path(tmp.name)
        try:
            with tmp as dst, urlopen(Request(url, headers=headers), timeout=120) as src:
                while block := src.read(1024 * 1024):
                    dst.write(block)
            verify(candidate, expected)
        except (OSError, ValueError) as error:
            print(f"Source unavailable or inconsistent: {error}", flush=True)
        else:
            if path.exists():
                verify(path, expected)
            else:
                candidate.replace(path)
            return path
        finally:
            candidate.unlink(missing_ok=True)
    raise RuntimeError(f"No verified download for {name}. See DATA.md for manual setup.")


def derived(path, data, expected, check):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Reconstructed {path.name}: SHA-256 {actual}, expected {expected}")
    if not check and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as dst:
            dst.write(data)
    verify(path, expected)


def subset(raw):
    stories = [part.strip() for part in raw.split("<|endoftext|>", 257)[1:257]]
    if len(set(stories)) != 256 or not all(stories):
        raise ValueError("Expected 256 distinct nonempty validation stories")
    return b"".join(
        (json.dumps({"text": s}, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for s in stories
    )


def tokenizer(path, size, ending=b"."):
    """Legacy llama2.c vocabulary and greedy, leftmost highest-score BPE."""
    raw = path.read_bytes()
    offset = 4
    vocab, scores = [], []
    for _ in range(size):
        score, length = struct.unpack_from("<fi", raw, offset)
        offset += 8
        vocab.append(raw[offset:offset+length])
        scores.append(score)
        offset += length
    if offset != len(raw):
        raise ValueError(f"Corrupt tokenizer: {path}")
    lookup = {token: i for i, token in enumerate(vocab) if i >= 259}

    def encode(text):
        ids = []
        for char in " " + text:
            buf = char.encode("utf-8")
            if buf in lookup:
                ids.append(lookup[buf])
            else:
                ids.extend(byte + 3 for byte in buf)
        while len(ids) > 1:
            best, where = -np.inf, None
            for i, (a, b) in enumerate(zip(ids, ids[1:])):
                code = lookup.get(vocab[a] + vocab[b])
                if code is not None and scores[code] > best:
                    best, where, merged = scores[code], i, code
            if where is None:
                break
            ids[where:where+2] = [merged]
        return [1, *ids]

    return encode, lookup[ending]


def context_bytes(stories, path, size, prefix, *, ending=b".", count=256):
    encode, target = tokenizer(path, size, ending)
    rows = []
    for story in stories:
        ids = encode(story[:prefix])
        if target not in ids[23:-2]:
            continue
        stop = ids.index(target, 23, len(ids)-2)
        rows.append(ids[stop-23:stop+1])
        if len(rows) == count:
            break
    ids = np.asarray(rows, dtype="<i8")
    if ids.shape != (count, 24) or not np.all(ids[:, -1] == target):
        raise ValueError(f"Invalid context panel for {path}")
    buf = io.BytesIO()
    np.lib.format.write_array(buf, ids, version=(1, 0), allow_pickle=False)
    return buf.getvalue()


def prepare(root, models, download=False, check=False):
    if "Shakespeare" in models:
        asset(root, "lm_data/input.txt", download)
    if models == {"Shakespeare"}:
        return
    full = root / TINY
    texts = root / TEXTS
    if full.exists() or not texts.exists():
        raw = asset(root, TINY, download).read_text(encoding="utf-8")
        derived(texts, subset(raw), TEXT_HASH, check)
    else:
        verify(texts, TEXT_HASH)
    stories = [json.loads(row)["text"] for row in texts.read_bytes().splitlines()]
    for group, vocab, size, prefix, out, digest in WINDOWS:
        if models & group:
            data = context_bytes(stories, asset(root, vocab, download), size, prefix)
            derived(root / out, data, digest, check)
    if "260K" in models:
        # Alternate final-token panel used by work/lm/compare.py.
        data = context_bytes(stories, root / "lm_pretrain/tok512.bin", 512, 250,
                             ending=b" the", count=192)
        derived(root / "lm/the.npy", data, THE_HASH, check)
    for label in DEFAULT:
        if label not in models:
            continue
        if label == "Smol":
            for file in ("model.safetensors", "tokenizer.json", "config.json"):
                asset(root, "smol/" + file, download)
        else:
            folder = "lm_pretrain" if label == "260K" else "lm15"
            asset(root, f"{folder}/stories{label}.bin", download)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK, help="directory with lm_data/, lm/, lm15/, …")
    parser.add_argument("--models", nargs="+", choices=(*DEFAULT, "texts", "Shakespeare"), default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="fetch missing inputs, verify and derive")
    mode.add_argument("--check", action="store_true", help="read-only verification, including context regeneration in memory")
    args = parser.parse_args()
    prepare(args.work.resolve(), set(args.models), args.download, args.check)


if __name__ == "__main__":
    main()
