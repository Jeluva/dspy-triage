import json

from triage.cli import main


def test_demo_offline(capsys):
    main(["demo"])
    rows = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [r["triage"]["category"] for r in rows] == ["billing", "bug", "account", "feature_request"]
    assert rows[0]["triage"]["identifiers"] == ["INV-2041"]
    assert rows[0]["triage"]["reply"]


def test_eval_offline(capsys):
    main(["--offline", "eval", "examples/tickets.jsonl"])
    assert "Score promedio: 1.00" in capsys.readouterr().out
