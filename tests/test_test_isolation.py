"""Tests for test-suite hermeticity (env_file opt-out and DB isolation)."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_merlina_env_file_blank_ignores_cwd_dotenv(tmp_path):
    """Setting MERLINA_ENV_FILE='' prevents Settings() from reading cwd/.env."""
    (tmp_path / ".env").write_text(
        "STORAGE_INTERNAL_ENDPOINT=http://127.0.0.1:9999\n"
        "STORAGE_INTERNAL_BUCKET=leaked-bucket\n"
        "ARTIFACT_STORE=internal\n",
        encoding="utf-8",
    )
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("STORAGE_", "ARTIFACT_", "MERLINA_ARTIFACT_"))
    }
    env["PYTHONPATH"] = str(ROOT)

    code = (
        "import json, config; "
        "print(json.dumps({"
        "'endpoint': config.settings.storage_internal_endpoint, "
        "'bucket': config.settings.storage_internal_bucket, "
        "'artifact_store': config.settings.artifact_store}))"
    )

    # With MERLINA_ENV_FILE="" -> .env ignored
    env_off = {**env, "MERLINA_ENV_FILE": ""}
    res_off = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path, env=env_off, capture_output=True, text=True, check=True,
    )
    data_off = json.loads(res_off.stdout.strip().splitlines()[-1])
    assert data_off == {"endpoint": None, "bucket": None, "artifact_store": None}

    # With MERLINA_ENV_FILE unset -> .env loaded as usual
    env_on = {k: v for k, v in env.items() if k != "MERLINA_ENV_FILE"}
    res_on = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path, env=env_on, capture_output=True, text=True, check=True,
    )
    data_on = json.loads(res_on.stdout.strip().splitlines()[-1])
    assert data_on == {
        "endpoint": "http://127.0.0.1:9999",
        "bucket": "leaked-bucket",
        "artifact_store": "internal",
    }


def test_conftest_redirects_default_database_path():
    """Pytest must never point default DATABASE_PATH at the live data/jobs.db."""
    db_path = Path(os.environ["DATABASE_PATH"]).resolve()
    live_db = (ROOT / "data" / "jobs.db").resolve()
    assert db_path != live_db
