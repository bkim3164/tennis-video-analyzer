"""Smoke tests: package imports and CLI argument handling."""

import importlib
import subprocess
import sys

import pytest

import tennis_analyzer
from tennis_analyzer.cli import build_parser, main

SUBPACKAGES = [
    "video",
    "pose",
    "segmentation",
    "data",
    "models",
    "training",
    "feedback",
]

# Subpackages whose import requires torch (skipped where torch is absent).
# ``training`` is not listed: its exports resolve lazily, so the package
# itself imports without torch (only ``training.loop`` needs it).
TORCH_SUBPACKAGES = {"models"}

# training exports that must resolve without torch installed.
TORCH_FREE_TRAINING_EXPORTS = [
    "LogisticBaseline",
    "confusion_matrix",
    "per_class_metrics",
    "build_report",
    "select_final_model",
    "wilson_interval",
    "iter_grid",
]


def test_version_is_set():
    assert tennis_analyzer.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackages_import(name):
    if name in TORCH_SUBPACKAGES:
        pytest.importorskip("torch")
    importlib.import_module(f"tennis_analyzer.{name}")


def test_parser_accepts_analyze():
    args = build_parser().parse_args(["analyze", "clip.mp4"])
    assert args.command == "analyze"
    assert args.video.name == "clip.mp4"


def test_analyze_missing_video_returns_error(tmp_path):
    missing = tmp_path / "nope.mp4"
    assert main(["analyze", str(missing)]) == 2


def test_analyze_existing_video_succeeds(tmp_path, capsys):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00")  # existence is all the stub checks
    assert main(["analyze", str(clip)]) == 0
    assert "under construction" in capsys.readouterr().out


def test_training_package_imports_nothing_eagerly():
    """Importing the package must not import any submodule (PEP 562 exports)."""
    code = (
        "import sys, tennis_analyzer.training as t; "
        "print(sorted(m for m in sys.modules if m.startswith('tennis_analyzer.training.')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


@pytest.mark.parametrize("name", TORCH_FREE_TRAINING_EXPORTS)
def test_training_exports_resolve_without_torch(name):
    training = importlib.import_module("tennis_analyzer.training")
    assert name in training.__all__
    assert getattr(training, name) is not None
    assert name in dir(training)


def test_training_unknown_attribute_raises():
    training = importlib.import_module("tennis_analyzer.training")
    with pytest.raises(AttributeError, match="no_such_symbol"):
        training.no_such_symbol  # noqa: B018 - attribute access is the test


def test_report_entry_point_runs_without_runpy_warning(tmp_path):
    """``python -m ...training.report`` must not trip runpy's double-import warning."""
    out = tmp_path / "evaluation.md"
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning",
            "-m",
            "tennis_analyzer.training.report",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--out",
            str(out),
            "--no-figures",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PENDING" in out.read_text()
