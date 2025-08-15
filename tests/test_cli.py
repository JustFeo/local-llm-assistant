from typer.testing import CliRunner

from lla.cli import app


def test_help():
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "local llm assistant" in result.stdout
