"""Startup flags fail clearly instead of raising inside the library."""

import os
import pathlib
import subprocess
import sys

import pytest

import brainstorm as bs


ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_parallel_count_defaults_and_clamps():
    assert bs.parse_parallel_count(["brainstorm.py"]) is None
    assert bs.parse_parallel_count(["brainstorm.py", "--parallel"]) == 3
    assert bs.parse_parallel_count(["brainstorm.py", "--parallel", "--resummarize"]) == 3
    assert bs.parse_parallel_count(["brainstorm.py", "--parallel", "2"]) == 2
    assert bs.parse_parallel_count(["brainstorm.py", "--parallel", "0"]) == 1
    assert bs.parse_parallel_count(["brainstorm.py", "--parallel", "9"]) == 5


def test_parallel_rejects_a_non_integer():
    with pytest.raises(SystemExit, match="integer"):
        bs.parse_parallel_count(["brainstorm.py", "--parallel", "three"])


def test_missing_credentials_follow_the_configured_client():
    assert bs.missing_llm_credentials() is None
    original = bs.config_list[0]["api_key"]
    bs.config_list[0]["api_key"] = None
    try:
        message = bs.missing_llm_credentials()
    finally:
        bs.config_list[0]["api_key"] = original
    assert message is not None
    assert "ANTHROPIC_API_KEY" in message


def test_cli_without_api_key_exits_before_the_chat(tmp_path):
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "brainstorm.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "ANTHROPIC_API_KEY is not set" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_help_exits_without_an_api_key(tmp_path):
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "brainstorm.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0
    assert "--parallel" in completed.stdout
    assert "--resummarize" in completed.stdout
    assert "Traceback" not in completed.stderr


def test_unknown_flag_does_not_start_a_session(tmp_path):
    env = os.environ.copy()
    env.pop("ANTHROPIC_API_KEY", None)
    completed = subprocess.run(
        [sys.executable, str(ROOT / "brainstorm.py"), "--not-a-flag"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode != 0
    assert "Unknown arguments: --not-a-flag" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_parallel_number_is_not_an_unknown_flag():
    assert bs.unknown_cli_args(["brainstorm.py", "--parallel", "3"]) == []
    assert bs.unknown_cli_args(["brainstorm.py", "--parallel", "--resummarize"]) == []
    assert bs.unknown_cli_args(["brainstorm.py", "extra"]) == ["extra"]


def test_parallel_prompts_cover_five_angles():
    prompts = bs.parallel_prompts(5)
    assert len(prompts) == 5
    assert len(set(prompts)) == 5
    assert prompts[0] == bs.INITIAL_PROMPT
    assert "falsify" in prompts[4]
    assert bs.parallel_prompts(1) == [bs.INITIAL_PROMPT]
    assert bs.parallel_prompts(0) == []


def test_autonomous_turn_restores_human_input():
    original = bs.user.human_input_mode
    replies = bs.user.max_consecutive_auto_reply
    with bs.AutonomousTurn(bs.user):
        assert bs.user.human_input_mode == "NEVER"
        assert bs.user.max_consecutive_auto_reply == 40
    assert bs.user.human_input_mode == original
    assert bs.user.max_consecutive_auto_reply == replies
