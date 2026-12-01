"""Cross-session memory survives bad files and attributes each rejection correctly."""

import json

import brainstorm as bs


EXPLORER_A = "Idea A " + ("quantized VLA scheduling " * 8)
EXPLORER_B = "Idea B " + ("flow matching lora " * 8)
CRITIC = "This is weak and incremental. Not a paper."


def test_identical_critic_messages_reject_each_preceding_idea(monkeypatch, tmp_path):
    memory_path = tmp_path / "memory.json"
    monkeypatch.setattr(bs, "MEMORY_FILE", str(memory_path))
    messages = [
        {"name": "senior_explorer", "content": EXPLORER_A},
        {"name": "harsh_critic", "content": CRITIC},
        {"name": "senior_explorer", "content": EXPLORER_B},
        {"name": "harsh_critic", "content": CRITIC},
    ]
    bs.update_memory_from_session(messages)
    memory = bs.load_memory()
    assert memory["rejected_directions"] == [
        EXPLORER_A.strip().split("\n")[0][:200],
        EXPLORER_B.strip().split("\n")[0][:200],
    ]
    assert memory["sessions"][-1]["locked"] is False
    assert len(memory["sessions"][-1]["ideas_discussed"]) == 2


def test_locked_idea_is_recorded_from_block_content(monkeypatch, tmp_path):
    monkeypatch.setattr(bs, "MEMORY_FILE", str(tmp_path / "memory.json"))
    bs.update_memory_from_session([
        {
            "name": "senior_explorer",
            "content": [{"type": "text", "text": "IDEA LOCKED: schedule the action expert"}],
        }
    ])
    memory = bs.load_memory()
    assert memory["sessions"][-1]["locked"] is True
    assert memory["locked_ideas"] == ["IDEA LOCKED: schedule the action expert"]


def test_corrupt_memory_file_does_not_raise(monkeypatch, tmp_path, capsys):
    path = tmp_path / "memory.json"
    path.write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(bs, "MEMORY_FILE", str(path))
    assert bs.load_memory() == {
        "sessions": [],
        "locked_ideas": [],
        "rejected_directions": [],
    }
    assert "Could not read" in capsys.readouterr().out


def test_partial_memory_file_fills_missing_lists(monkeypatch, tmp_path):
    path = tmp_path / "memory.json"
    path.write_text('{"sessions": [{"date": "2026-06-01", "rounds": 2}]}', encoding="utf-8")
    monkeypatch.setattr(bs, "MEMORY_FILE", str(path))
    memory = bs.load_memory()
    assert memory["rejected_directions"] == []
    assert memory["locked_ideas"] == []
    context = bs.get_memory_context()
    assert "2026-06-01" in context
    assert "2 rounds" in context


def test_non_object_memory_file_resets(monkeypatch, tmp_path, capsys):
    path = tmp_path / "memory.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    monkeypatch.setattr(bs, "MEMORY_FILE", str(path))
    assert bs.load_memory()["sessions"] == []
    assert "not a JSON object" in capsys.readouterr().out


def test_session_history_is_capped(monkeypatch, tmp_path):
    path = tmp_path / "memory.json"
    monkeypatch.setattr(bs, "MEMORY_FILE", str(path))
    for _ in range(25):
        bs.update_memory_from_session([{"name": "researcher_you", "content": "continue"}])
    assert len(bs.load_memory()["sessions"]) == 20


def test_unreadable_summary_is_skipped(monkeypatch, tmp_path, capsys):
    summaries = tmp_path / "summaries"
    summaries.mkdir()
    good = summaries / "good.md"
    good.write_text("A real summary.", encoding="utf-8")
    bad = summaries / "bad.md"
    bad.write_bytes(b"\xff\xfe not utf-8")
    monkeypatch.setattr(bs, "SUMMARIES_DIR", str(summaries))
    text = bs.load_reference_papers()
    assert "A real summary." in text
    assert "bad.md" not in text
    assert "Skipping bad.md" in capsys.readouterr().out


def test_blank_memory_entries_are_omitted(monkeypatch, tmp_path):
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps({
            "sessions": [],
            "locked_ideas": ["\n", "IDEA LOCKED: keep the action expert"],
            "rejected_directions": ["  ", "do not repeat this direction"],
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(bs, "MEMORY_FILE", str(path))
    text = bs.get_memory_context()
    assert "keep the action expert" in text
    assert "do not repeat this direction" in text
    assert "\n  - \n" not in text
    assert "\n  -  \n" not in text
