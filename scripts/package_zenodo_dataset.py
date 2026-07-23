#!/usr/bin/env python3
"""Create a deterministic ZIP archive from a verified dataset candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from exact_kan.dataset_builder import verify_dataset_checksums


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "artifacts/exactkan-explainbench-v0.1.0"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else dataset.parent / f"{dataset.name}.zip"
    )
    if output.exists():
        raise FileExistsError(f"archive already exists: {output}")
    checks = verify_dataset_checksums(dataset)
    if not checks or not all(checks.values()):
        raise RuntimeError("refusing to archive a dataset with bad checksums")

    with zipfile.ZipFile(
        output,
        mode="x",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in sorted(item for item in dataset.rglob("*") if item.is_file()):
            relative = Path(dataset.name) / path.relative_to(dataset)
            info = zipfile.ZipInfo(
                relative.as_posix(), date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)

    print(
        json.dumps(
            {
                "archive": str(output),
                "size_bytes": output.stat().st_size,
                "sha256": sha256(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
