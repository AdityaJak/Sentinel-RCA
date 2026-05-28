#!/usr/bin/env python3
"""Download a Loghub dataset for ingestion.

Loghub is hosted on Zenodo (and historically on GitHub LFS). This script
fetches the public archive, extracts the requested log file, and writes it
to ``data/raw/``.

Usage:
    python scripts/fetch_loghub.py --dataset hdfs
    python scripts/fetch_loghub.py --dataset bgl --out data/raw/bgl.log
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# Loghub v3 Zenodo record URLs. If these change, update here.
DATASETS: dict[str, dict[str, str]] = {
    "hdfs": {
        "url": "https://zenodo.org/records/8196385/files/HDFS_v1.zip",
        "inner_path": "HDFS_v1/HDFS.log",
        "default_out": "data/raw/hdfs.log",
    },
    "bgl": {
        "url": "https://zenodo.org/records/8196385/files/BGL.zip",
        "inner_path": "BGL/BGL.log",
        "default_out": "data/raw/bgl.log",
    },
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("content-length") or 0)
        read = 0
        chunk = 1 << 20
        while buf := resp.read(chunk):
            out.write(buf)
            read += len(buf)
            if total:
                pct = 100 * read / total
                print(f"\r  {read/1e6:7.1f} / {total/1e6:7.1f} MB ({pct:5.1f}%)", end="", file=sys.stderr)
        print(file=sys.stderr)


def _extract(archive: Path, inner: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zf:
            with zf.open(inner) as src, out.open("wb") as dst:
                while buf := src.read(1 << 20):
                    dst.write(buf)
    elif archive.suffix in (".tar", ".gz", ".tgz"):
        with tarfile.open(archive) as tf:
            member = tf.getmember(inner)
            extracted = tf.extractfile(member)
            if extracted is None:
                raise RuntimeError(f"could not extract {inner}")
            with out.open("wb") as dst:
                while buf := extracted.read(1 << 20):
                    dst.write(buf)
    else:
        raise ValueError(f"unsupported archive format: {archive.suffix}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(1 << 20):
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS.keys()))
    ap.add_argument("--out", type=Path, default=None, help="Output path")
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    meta = DATASETS[args.dataset]
    out_path = args.out or Path(meta["default_out"])
    archive_path = Path("data/raw") / Path(meta["url"]).name

    if not archive_path.exists():
        _download(meta["url"], archive_path)
    else:
        print(f"already downloaded: {archive_path}", file=sys.stderr)

    _extract(archive_path, meta["inner_path"], out_path)
    size_mb = out_path.stat().st_size / 1e6
    print(f"wrote {out_path} ({size_mb:.1f} MB)")
    print(f"sha256: {_sha256(out_path)}")

    if not args.keep_archive:
        archive_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
