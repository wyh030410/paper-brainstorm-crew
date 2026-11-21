"""Transcripts keep both sessions when two finish in the same minute."""

from datetime import datetime

import brainstorm as bs


WHEN = datetime(2026, 7, 16, 16, 8)


def test_second_export_in_the_same_minute_does_not_overwrite(tmp_path):
    first = bs.export_session(
        [{"name": "senior_explorer", "content": "first idea"}],
        sessions_dir=str(tmp_path),
        when=WHEN,
    )
    second = bs.export_session(
        [{"name": "senior_explorer", "content": "second idea"}],
        sessions_dir=str(tmp_path),
        when=WHEN,
    )
    assert first.endswith("20260716-1608.md")
    assert second.endswith("20260716-1608-2.md")
    assert "first idea" in open(first, encoding="utf-8").read()
    assert "second idea" in open(second, encoding="utf-8").read()


def test_export_renders_block_content_and_extracts_locked_ideas(tmp_path):
    path = bs.export_session(
        [
            {"name": "chat_manager", "content": None},
            {
                "name": "senior_explorer",
                "content": [{"type": "text", "text": "IDEA LOCKED: quantize the action expert"}],
            },
        ],
        sessions_dir=str(tmp_path),
        when=WHEN,
    )
    text = open(path, encoding="utf-8").read()
    assert "IDEA LOCKED: quantize the action expert" in text
    assert "# LOCKED IDEAS" in text
    assert "None" not in text.split("# LOCKED IDEAS")[0]


def test_export_path_keeps_the_documented_minute_stamp(tmp_path):
    path = bs.session_export_path(str(tmp_path), WHEN)
    assert path.endswith("20260716-1608.md")


def test_third_export_in_the_same_minute_gets_a_third_name(tmp_path):
    bs.export_session([{"name": "senior_explorer", "content": "one"}], sessions_dir=str(tmp_path), when=WHEN)
    bs.export_session([{"name": "senior_explorer", "content": "two"}], sessions_dir=str(tmp_path), when=WHEN)
    third = bs.export_session([{"name": "senior_explorer", "content": "three"}], sessions_dir=str(tmp_path), when=WHEN)
    assert third.endswith("20260716-1608-3.md")
    assert "three" in open(third, encoding="utf-8").read()
