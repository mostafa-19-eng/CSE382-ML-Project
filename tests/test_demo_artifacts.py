"""Fast negative checks plus optional checks of complete local artifact sets."""
import json
import numpy as np
import pandas as pd
import pytest
from demo.artifact_builders import manifest as meta
from demo.artifact_builders.checks import verify
from demo.artifact_builders.clustering import mapping, cc
from demo.artifact_builders.classification import booking_features
from scripts import build_artifacts


def test_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="--task regression"):
        verify("regression", tmp_path)


def test_refuse_incomplete_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(meta, "ROOT", tmp_path)
    folder = tmp_path / "classification"
    folder.mkdir()
    sentinel = folder / "dt.joblib"
    sentinel.write_bytes(b"existing")
    with pytest.raises(FileNotFoundError):
        build_artifacts.build("classification")
    assert sentinel.read_bytes() == b"existing"


def test_compatibility_before_deserialization(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"provenance": {}}))
    with pytest.raises(ValueError, match="environment"):
        verify("clustering", tmp_path)


def test_corrupt_file(tmp_path):
    files = {"kmeans.joblib": "incorrect", "kmeans.npz": "incorrect"}
    (tmp_path / "manifest.json").write_text(json.dumps({
        "provenance": meta.provenance("clustering"), "files": files}))
    for f in files:
        (tmp_path / f).write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum"):
        verify("clustering", tmp_path)


def test_membership_permutation():
    saved = pd.read_csv(cc.RESULTS / "cluster_assignments.csv").kmeans_optimized.to_numpy()
    labels = (saved + 1) % 3
    inverse = mapping(labels)
    np.testing.assert_array_equal([inverse[i] for i in labels], saved)
    labels[0] = (labels[0] + 1) % 3
    with pytest.raises(ValueError, match="memberships"):
        mapping(labels)


def test_guests_derived():
    frame = pd.DataFrame(dict(Adults=[2], Children=[1.0], Babies=[1], TotalGuests=[99]))
    assert booking_features(frame).TotalGuests.item() == 4


@pytest.mark.parametrize("task", meta.NAMES)
def test_local_bundle(task):
    folder = meta.ROOT / task
    if not folder.exists():
        pytest.skip(f"Build {task} to exercise the local bundle")
    verify(task, folder)
