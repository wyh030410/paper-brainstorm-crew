"""Session cost estimates stay attached to the transcript they describe."""

import brainstorm as bs


def _estimate(messages):
    """The same character/4 formula CostTracker documents, computed independently."""
    input_tokens = 0
    output_tokens = 0
    context_chars = 0
    for msg in messages:
        content = msg.get("content") or ""
        output_tokens += len(content) // 4
        input_tokens += context_chars // 4
        context_chars += len(content)
    return input_tokens, output_tokens


def test_full_transcript_matches_the_character_formula():
    messages = [
        {"content": "abcd" * 10},
        {"content": "efgh" * 5},
        {"content": ""},
        {"content": None},
    ]
    tracker = bs.CostTracker()
    tracker.update_from_messages(messages)
    assert (tracker.total_input_tokens, tracker.total_output_tokens) == _estimate(messages)
    assert tracker.rounds == 4


def test_recounting_the_same_transcript_is_idempotent():
    messages = [{"content": "a" * 80}, {"content": "b" * 40}]
    tracker = bs.CostTracker()
    tracker.update_from_messages(messages)
    first = (tracker.total_input_tokens, tracker.total_output_tokens, tracker.get_cost("gpt-4o"))
    tracker.update_from_messages(messages)
    second = (tracker.total_input_tokens, tracker.total_output_tokens, tracker.get_cost("gpt-4o"))
    assert first == second


def test_replaced_transcript_does_not_keep_the_previous_session():
    """The UI clears groupchat.messages between sessions. The old cursor skipped that."""
    long_session = [{"content": "a" * 400}, {"content": "b" * 400}, {"content": "c" * 400}]
    short_session = [{"content": "d" * 40}]
    tracker = bs.CostTracker()
    tracker.update_from_messages(long_session)
    long_cost = tracker.get_cost("gpt-4o")
    tracker.update_from_messages(short_session)
    assert tracker.rounds == 1
    assert (tracker.total_input_tokens, tracker.total_output_tokens) == _estimate(short_session)
    assert tracker.get_cost("gpt-4o") < long_cost


def test_dated_snapshot_uses_the_undated_model_price():
    tracker = bs.CostTracker()
    tracker.update_from_messages([{"content": "x" * 4000}])
    dated = tracker.get_cost("claude-sonnet-4-5-20250929")
    undated = tracker.get_cost("claude-sonnet-4-5")
    opus = tracker.get_cost("claude-opus-4-5")
    assert dated == undated
    assert dated != opus


def test_unknown_model_still_falls_back_to_opus_pricing():
    tracker = bs.CostTracker()
    tracker.update_from_messages([{"content": "x" * 400}])
    assert tracker.get_cost("gpt-4o-mini") == tracker.get_cost("claude-opus-4-5")
    assert tracker.get_cost("gpt-4o-mini") != tracker.get_cost("gpt-4o")


def test_list_content_is_counted_as_text_not_as_a_crash():
    tracker = bs.CostTracker()
    tracker.update_from_messages([
        {"content": [{"type": "text", "text": "abcd" * 10}]},
    ])
    assert tracker.total_output_tokens == len("abcd" * 10) // 4


def test_non_string_model_uses_opus_prices():
    tracker = bs.CostTracker()
    tracker.update_from_messages([{"content": "x" * 400}])
    assert tracker.get_cost(None) == tracker.get_cost("claude-opus-4-5")


def test_summary_names_the_opus_fallback(capsys):
    tracker = bs.CostTracker()
    tracker.update_from_messages([{"content": "hello"}])
    tracker.print_summary("gpt-4o-mini")
    assert "priced as claude-opus-4-5" in capsys.readouterr().out
    tracker.print_summary("claude-sonnet-4-5")
    assert "priced as" not in capsys.readouterr().out
    assert bs.model_price_is_fallback("claude-sonnet-4-5-20250929") is False
