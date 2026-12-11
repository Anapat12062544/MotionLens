"""The workflow on main is the gate: lockfile install, pytest, and ruff."""

from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"


def test_ci_runs_uv_pytest_and_ruff_on_push_to_main():
    text = WORKFLOW.read_text()
    assert "push:" in text
    assert "- main" in text or "[main]" in text
    assert "astral-sh/setup-uv@" in text
    assert "enable-cache: true" in text
    assert 'python-version: "3.11"' in text
    assert "uv python install 3.11" in text
    assert "uv sync --locked --group dev" in text
    assert "uv run pytest" in text
    assert "uv run ruff check" in text
