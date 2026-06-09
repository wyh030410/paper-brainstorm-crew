"""The install bounds are part of the product: an unpinned pip install breaks."""

import pathlib


ROOT = pathlib.Path(__file__).resolve().parents[1]
REQUIREMENTS = (ROOT / "requirements.txt").read_text(encoding="utf-8")


def _requirement_line(package: str) -> str:
    prefix = package.lower()
    for line in REQUIREMENTS.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.lower().startswith(prefix):
            return stripped.replace(" ", "")
    raise AssertionError(f"{package} is not listed in requirements.txt")


def test_pyautogen_stays_on_the_02_line():
    line = _requirement_line("pyautogen")
    assert "<0.3" in line
    assert ">=0.2.30" in line


def test_anthropic_stays_below_1():
    line = _requirement_line("anthropic")
    assert "<1" in line
    assert ">=0.40.0" in line


def test_gradio_stays_on_v5():
    line = _requirement_line("gradio")
    assert "<6" in line
    assert ">=5.0.0" in line


def test_autogen_can_import_its_anthropic_client():
    """Regression: anthropic>=1 removes Completion and this import dies."""
    from autogen.oai.anthropic import AnthropicClient

    assert AnthropicClient.__name__ == "AnthropicClient"
