"""Build a new task directory atomically or verify an existing one."""
import argparse
from datetime import datetime, timezone
from importlib import import_module
import json
from tempfile import TemporaryDirectory
from demo.artifact_builders import manifest as meta
from demo.artifact_builders.checks import inspect_model, verify
from demo.artifact_builders.stage import save
from pathlib import Path


def publish(task, folder, before):
    entries = {n: inspect_model(folder, n) for n in meta.NAMES[task]}
    if meta.provenance(task) != before:
        raise ValueError("Inputs changed during build")
    info = {"created_utc": datetime.now(timezone.utc).isoformat(), "provenance": before,
            "models": entries, "files": {f.name: meta.checksum(f) for f in folder.iterdir()
                                         if f.suffix in (".joblib", ".npz")}}
    with (folder / "manifest.json").open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
    meta.validate(folder, task)
    destination = meta.ROOT / task
    if destination.exists():
        raise FileExistsError(destination)
    folder.rename(destination)


def build(task):
    target = meta.ROOT / task
    if target.exists():
        print(f"Existing {target}, verifying without overwrite")
        verify(task, target)
        return
    meta.ROOT.mkdir(exist_ok=True)
    before = meta.provenance(task)
    module = import_module(f"demo.artifact_builders.{task}")
    with TemporaryDirectory(dir=meta.ROOT) as tmp:
        folder = Path(tmp) / task
        folder.mkdir()
        for name in meta.NAMES[task]:
            print(f"Building {name}", flush=True)
            args = [name] if task in ("classification", "transformations") else []
            obj, X = module.build(*args)
            save(folder, name, obj, X)
            del obj, X
        publish(task, folder, before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", choices=meta.NAMES)
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    for task in meta.NAMES if args.all else [args.task]:
        build(task)
