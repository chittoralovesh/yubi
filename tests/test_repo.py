"""Submission-protocol conformance: mandated layout, pinning and write-up length."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mandated_layout_exists():
    for name in ("README.md", "SUBMISSION.md", "Dockerfile", "Makefile", "pyproject.toml", "requirements.lock"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / "src").is_dir() and (ROOT / "tests").is_dir()


def test_submission_within_word_limit():
    words = re.findall(r"\S+", (ROOT / "SUBMISSION.md").read_text(encoding="utf-8"))
    assert len(words) <= 800, len(words)


def test_every_dependency_is_hash_pinned():
    lock = (ROOT / "requirements.lock").read_text()
    pin = re.compile(r"^[A-Za-z0-9_.\-]+==\S+")
    blocks: list[list[str]] = []
    for line in lock.splitlines():
        if pin.match(line):
            blocks.append([line])
        elif blocks:
            blocks[-1].append(line)
    assert len(blocks) >= 20
    for block in blocks:
        assert any("--hash=sha256:" in ln for ln in block), block[0]
    assert "@sha256:" in (ROOT / "Dockerfile").read_text()
