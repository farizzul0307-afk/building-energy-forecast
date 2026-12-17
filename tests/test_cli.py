import json

from energyfc.cli import main


def test_generate(tmp_path):
    assert main(["generate", "--days", "20", "--per-type", "1", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "hourly_data.csv").exists()


def test_run_writes_outputs(tmp_path):
    assert main(["run", "--days", "60", "--per-type", "1", "--folds", "1", "--fold-days", "7", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "summary.md").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 3
    data = json.loads((tmp_path / "explorer_data.json").read_text())
    assert len(data["buildings"]) == 4
