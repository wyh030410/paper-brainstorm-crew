"""Saved papers and proposals stay inside their directories."""

import os

import pytest

import brainstorm as bs
import ui


def test_save_proposal_keeps_the_historical_slug(monkeypatch, tmp_path):
    monkeypatch.setattr(bs, "PROPOSALS_DIR", str(tmp_path))
    message = bs.save_proposal("Quantized VLA", "# Hello")
    path = tmp_path / "quantized-vla.md"
    assert path.read_text(encoding="utf-8") == "# Hello"
    assert str(path) in message
    related = bs.save_related_work("Quantized VLA", "prior work")
    assert str(tmp_path / "quantized-vla-related-work.md") in related


def test_slashes_in_a_title_cannot_escape_proposals(monkeypatch, tmp_path):
    monkeypatch.setattr(bs, "PROPOSALS_DIR", str(tmp_path))
    bs.save_proposal("../../etc/passwd", "not a secret")
    written = list(tmp_path.iterdir())
    assert len(written) == 1
    assert written[0].parent == tmp_path
    assert written[0].read_text(encoding="utf-8") == "not a secret"
    assert bs.slugify_title("???") == "untitled"


def test_read_proposal_rejects_paths_outside_the_directory(monkeypatch, tmp_path):
    proposals = tmp_path / "proposals"
    proposals.mkdir()
    secret = tmp_path / ".env"
    secret.write_text("ANTHROPIC_API_KEY=real", encoding="utf-8")
    (proposals / "idea.md").write_text("body", encoding="utf-8")
    monkeypatch.setattr(bs, "PROPOSALS_DIR", str(proposals))

    assert bs.resolve_proposal_filename("../../.env") is None
    assert bs.resolve_proposal_filename("/etc/passwd") is None
    assert bs.resolve_proposal_filename("..") is None
    assert ui.read_proposal("../../.env") == "文件不存在"
    assert ui.read_proposal("idea.md") == "body"
    assert "idea.md" in ui.list_proposals()


def test_publish_new_file_does_not_overwrite(tmp_path):
    source = tmp_path / "incoming.pdf"
    source.write_bytes(b"%PDF-new")
    dest = tmp_path / "docs" / "paper.pdf"
    dest.parent.mkdir()
    dest.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        bs.publish_new_file(str(source), str(dest))
    assert dest.read_bytes() == b"keep"


def test_publish_new_file_writes_bytes(tmp_path):
    source = tmp_path / "incoming.pdf"
    source.write_bytes(b"%PDF-new")
    dest = tmp_path / "paper.pdf"
    bs.publish_new_file(str(source), str(dest))
    assert dest.read_bytes() == b"%PDF-new"


def test_publish_falls_back_when_hard_links_are_unsupported(monkeypatch, tmp_path):
    def refuse_link(*_args, **_kwargs):
        raise OSError("operation not supported")

    monkeypatch.setattr(os, "link", refuse_link)
    source = tmp_path / "incoming.pdf"
    source.write_bytes(b"%PDF-fallback")
    dest = tmp_path / "paper.pdf"
    bs.publish_new_file(str(source), str(dest))
    assert dest.read_bytes() == b"%PDF-fallback"


def test_clip_paper_text_marks_the_cut():
    import pytest
    body = "A" * 200
    clipped = bs.clip_paper_text(body, limit=80)
    assert clipped.startswith("A")
    assert "truncated" in clipped
    assert len(clipped) <= 80
    assert bs.clip_paper_text("short", limit=30) == "short"
    with pytest.raises(ValueError):
        bs.clip_paper_text("x", limit=0)


def test_slug_drops_newlines_and_caps_length():
    assert bs.slugify_title("Hello\nWorld") == "helloworld"
    assert bs.slugify_title("Quantized VLA") == "quantized-vla"
    long = bs.slugify_title("word " * 40)
    assert len(long) <= bs.SLUG_MAX_LEN
    assert "\n" not in long


def test_non_text_proposal_is_not_written(monkeypatch, tmp_path):
    monkeypatch.setattr(bs, "PROPOSALS_DIR", str(tmp_path))
    message = bs.save_proposal("Quantized VLA", None)
    assert "must be a string" in message
    assert list(tmp_path.iterdir()) == []
    message = bs.save_related_work("Quantized VLA", ["not", "text"])
    assert "must be a string" in message
    assert list(tmp_path.iterdir()) == []


def test_pdf_upload_name_rejects_non_pdfs():
    assert bs.pdf_upload_name("papers/QuantVLA.pdf") == "QuantVLA.pdf"
    assert bs.pdf_upload_name("notes.txt") is None
    assert bs.pdf_upload_name("..") is None
    assert bs.pdf_upload_name("bad\nname.pdf") is None


def test_publish_missing_source_raises(tmp_path):
    dest = tmp_path / "paper.pdf"
    with pytest.raises(FileNotFoundError):
        bs.publish_new_file(str(tmp_path / "missing.pdf"), str(dest))
    assert not dest.exists()
