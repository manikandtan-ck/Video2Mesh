import json

from mac_3d_recon_poc.utils.logging import JsonlLogger
from mac_3d_recon_poc.utils.paths import next_run_dir
from mac_3d_recon_poc.utils.profiling import profile_stage


def test_next_run_dir_uses_next_numeric_suffix(tmp_path) -> None:
    (tmp_path / "run_001").mkdir()
    (tmp_path / "run_003").mkdir()
    (tmp_path / "notes").mkdir()

    assert next_run_dir(tmp_path).name == "run_004"


def test_jsonl_logger_writes_structured_event(tmp_path) -> None:
    log_path = tmp_path / "run.jsonl"
    logger = JsonlLogger(log_path, echo=False)

    logger.info("stage started", stage="config", run_id="run_001")

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert payload["level"] == "info"
    assert payload["message"] == "stage started"
    assert payload["stage"] == "config"
    assert payload["data"]["run_id"] == "run_001"
    assert "timestamp" in payload


def test_profile_stage_populates_duration_and_memory() -> None:
    with profile_stage("config") as profile:
        values = [index for index in range(10)]

    assert values[-1] == 9
    assert profile.name == "config"
    assert profile.duration_s >= 0
    assert profile.peak_memory_mb is not None
