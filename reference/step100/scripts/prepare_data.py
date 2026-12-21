"""Fetch pinned OPSD/evaluation data and remove exact train/evaluation overlaps.

Usage: python scripts/prepare_data.py --data-dir /path/to/datasets
"""

import argparse
import hashlib
import json
import tempfile
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import requests


# HF dataset revision, path, size and LFS SHA-256 from the dataset tree API.
TRAIN = "siyanzhao/Openthoughts_math_30k_opsd/resolve/1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62/data"
SOURCES = {
    "train-0.parquet": (
        f"{TRAIN}/train-00000-of-00002.parquet", 146872297,
        "d0cb1cfc402f211bc3527c6c23cac0561b461dce0bbdd2679c5b9c045ee1cc21",
    ),
    "train-1.parquet": (
        f"{TRAIN}/train-00001-of-00002.parquet", 133035982,
        "da396c34d82405c1aeda1f5fa4531140d717a68bbdcdc5ddc99f079d6e13cd26",
    ),
    "aime24.parquet": (
        "HuggingFaceH4/aime_2024/resolve/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/"
        "data/train-00000-of-00001.parquet", 81670,
        "26139847601a5037c237d5928b195e7260ca8074cf4f264b794af42847f79ccf",
    ),
    "aime25.parquet": (
        "yentinglin/aime_2025/resolve/6f71d77b0b89b9dabe07ab466c51df33f514df7f/"
        "data/train-00000-of-00001-243207c6c994e1bd.parquet", 14903,
        "b74b507c1a4de7c9fafd2c83dfe2ef7b80579bcf0e0a754a1765db0f21c205fc",
    ),
    "hmmt25.parquet": (
        "MathArena/hmmt_feb_2025/resolve/6fdc4277120810ff75aa22d2d5489b91f7a262a1/"
        "data/train-00000-of-00001.parquet", 9191,
        "ccca64d248b89dc0765e40b893fe4ebeab242226a4336027d95d256886a3d5f2",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(path, workers):
    source, size, expected = SOURCES[path.name]
    url = f"https://huggingface.co/datasets/{source}"
    chunk = 4 * 1024 * 1024

    def download(start):
        end = min(start + chunk, size) - 1
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{end}"}
                with requests.get(url, headers=headers, timeout=(15, 60), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise OSError("Incorrect HTTP range")
                    elif end - start + 1 != size:
                        raise OSError("Server ignored HTTP range")
                    data = response.content
                    if len(data) != end - start + 1:
                        raise OSError("Incomplete download")
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        with temporary.open("r+b") as stream:
            stream.seek(start)
            stream.write(data)

    if not path.exists() or path.stat().st_size != size or sha256(path) != expected:
        print(f"Fetching {path.name} ({size:,} bytes)", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as work:
            temporary = Path(work) / path.name
            temporary.touch()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(download, range(0, size, chunk)))
            if sha256(temporary) != expected:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
            temporary.replace(path)
    return {"url": url, "bytes": size, "sha256": expected, "rows": pq.read_metadata(path).num_rows}


def problem_key(text):
    # Do not lowercase variables or strip mathematical symbols or LaTeX.
    return " ".join(unicodedata.normalize("NFC", text).split())


def clean(train, held_out):
    seen = set()
    keep = []
    invalid = duplicates = overlaps = 0
    for i, (problem, solution) in enumerate(zip(train["problem"], train["solution"])):
        key = problem_key(problem.as_py() or "")
        if not key or not (solution.as_py() or "").strip():
            invalid += 1
        elif key in held_out:
            overlaps += 1
        elif key in seen:
            duplicates += 1
        else:
            seen.add(key)
            keep.append(i)
    return train.take(keep), {
        "input_rows": len(train),
        "removed_empty_rows": invalid,
        "removed_eval_overlap_rows": overlaps,
        "removed_train_duplicate_rows": duplicates,
        "output_rows": len(keep),
        "unique_eval_problems": len(held_out),
        "match_rule": "NFC, strip and collapse whitespace, case-sensitive, keep first valid original row",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.data_dir
    root.mkdir(parents=True, exist_ok=True)
    sources = {name: fetch(root / name, args.workers) for name in SOURCES}
    shards = []
    held_out = set()
    for name in sources:
        if name.startswith("train-"):
            shards.append(pq.read_table(root / name, columns=["problem", "solution"]))
        else:
            problems = pq.read_table(root / name, columns=["problem"])["problem"].to_pylist()
            held_out.update(problem_key(problem) for problem in problems)
    table, stats = clean(pa.concat_tables(shards), held_out)
    output = root / "train_clean.parquet"
    with tempfile.TemporaryDirectory(dir=root) as work:
        temporary = Path(work) / output.name
        # The source's Hugging Face metadata describes columns omitted from this file.
        table = table.replace_schema_metadata(None)
        pq.write_table(table, temporary, compression="zstd")
        pilot = Path(work) / "pilot.parquet"
        pq.write_table(table.slice(0, 8), pilot)
        manifest = {
            "inputs": sources,
            "cleaning": stats,
            "output": {"name": output.name, "bytes": temporary.stat().st_size,
                       "sha256": sha256(temporary), "rows": pq.read_metadata(temporary).num_rows},
            "pyarrow_version": pa.__version__,
        }
        audit = Path(work) / "data_manifest.json"
        audit.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        pilot.replace(root / pilot.name)
        audit.replace(root / audit.name)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
