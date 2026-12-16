"""Read attested development data and publish isolated run directories."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ..features import feature_columns, get_feature_set
from .cleaning import ID_COLUMNS, normalize_identifier

DEFAULT_PROCESSED = Path("data/processed")
DEVELOPMENT_SCOPE = "supervised-development-v1"
_HOLDOUT_NAME = re.compile(r"^(?:test|holdout|final[-_]test)(?:[._-]|$)", re.I)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def development_path(path: Path) -> Path:
    """Reject conventional holdout paths, including aliases to holdout files."""
    resolved = path.resolve()
    for candidate in (path, resolved):
        if (_HOLDOUT_NAME.match(candidate.name)
                or any(part.casefold() in {"test", "holdout", "final_test", "final-test"}
                       for part in candidate.parts[:-1])):
            raise ValueError(f"Holdout path is outside the development protocol: {path}")
    return resolved


def _read_csv(stream, **options) -> pd.DataFrame:
    lines = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
    header = next(csv.reader(lines), [])
    if len(header) != len(set(header)) or not header or "" in header:
        raise ValueError("CSV column names must be unique and nonempty")
    lines.seek(0)
    return pd.read_csv(lines, **options)


def read_development_csv(path: Path, **options) -> pd.DataFrame:
    path = development_path(path)
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        return _read_csv(stream, **options)


def read_manifest(path: Path, task: str) -> tuple[dict[str, pd.DataFrame], dict]:
    """Read only development files whose checksums a data custodian attested."""
    path = development_path(path)
    declaration = json.loads(path.read_text(encoding="utf-8-sig"))
    if (declaration.get("scope") != DEVELOPMENT_SCOPE or declaration.get("task") != task
            or declaration.get("representation") not in {"engineered", "raw"}
            or set(declaration.get("files", {})) != {"train", "val"}):
        raise ValueError("Expected a task-specific development-only train/val manifest")
    entries = declaration["files"]
    paths = {split: development_path(path.parent / entries[split]["path"])
             for split in ("train", "val")}
    if paths["train"] == paths["val"]:
        raise ValueError("Development train and validation must reference different files")
    frames = {}
    for split, source in paths.items():
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entries[split]["sha256"]:
            raise ValueError(f"{split} development SHA-256 mismatch")
        if source.suffix.lower() == ".gz":
            payload = gzip.decompress(payload)
        with io.BytesIO(payload) as stream:
            frame = _read_csv(stream, dtype=dict.fromkeys(ID_COLUMNS, "string"))
        if "Split" in frame and not frame["Split"].eq(split).all():
            raise ValueError(f"{split} file contains rows declared outside its development split")
        frames[split] = frame
    return frames, declaration


@contextmanager
def publish_run(output: Path):
    """Publish a complete, new run directory only after all writers succeed."""
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new run directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staged-run-", dir=output.parent) as directory:
        staged = Path(directory) / "results"
        staged.mkdir()
        yield staged
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Run directory already exists: {output}")
        staged.rename(output)


def load_task_split(task: str, split: str, processed_dir: str = DEFAULT_PROCESSED,
                    with_groups: bool = False):
    """Read historical engineered development data or the legacy clustering export."""
    fs = get_feature_set(task)
    root = Path(processed_dir) / task
    if task == "clustering":
        df = pd.read_csv(root / "clustering_all.csv")
    else:
        if split not in ("train", "val"):
            raise ValueError("Only train and val are available in the development loader")
        df = read_development_csv(root / f"{split}.csv", dtype=dict.fromkeys(ID_COLUMNS, "string"))
    for col in ID_COLUMNS:
        if col in df:
            df[col] = normalize_identifier(df[col])
    X = df[feature_columns(task)]
    y = df[fs["target"]] if fs["target"] else None
    return (X, y, df["GroupId"]) if with_groups else (X, y)
