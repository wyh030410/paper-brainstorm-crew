"""Crash-safe text replacement."""

import os

import pytest

import brainstorm as bs


def test_write_text_atomic_replaces_existing_contents(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("old", encoding="utf-8")
    bs.write_text_atomic(str(path), "new text")
    assert path.read_text(encoding="utf-8") == "new text"
    leftovers = [name for name in os.listdir(tmp_path) if name.startswith(".tmp-")]
    assert leftovers == []


def test_write_text_atomic_keeps_the_old_file_when_replace_fails(monkeypatch, tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("keep", encoding="utf-8")

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        bs.write_text_atomic(str(path), "lost")
    assert path.read_text(encoding="utf-8") == "keep"
    leftovers = [name for name in os.listdir(tmp_path) if name.startswith(".tmp-")]
    assert leftovers == []
