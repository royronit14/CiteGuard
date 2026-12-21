"""
System Acceptance Test (SAT) Conftest & Process Management Fixtures.
"""

import os
import sys
import time
import json
import uuid
import socket
import subprocess
import pytest
import httpx
from pathlib import Path


def find_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def system_run_dir() -> Path:
    """Create a unique isolated run directory for this SAT session."""
    run_id = f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(".system-test-runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "data").mkdir(exist_ok=True)
    return run_dir


@pytest.fixture(scope="session")
def api_server(system_run_dir):
    """Launch the actual FastAPI application as an isolated subprocess."""
    port = find_free_port()
    data_root = system_run_dir / "data"
    log_file_path = system_run_dir / "app.log"

    env = os.environ.copy()
    env["CITEGUARD_DATA_ROOT"] = str(data_root.resolve())
    env["APP_ENV"] = "development"
    env["JWT_SECRET_KEY"] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    # Start uvicorn process
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]

    log_file = open(log_file_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=Path(__file__).resolve().parents[2],
    )

    base_url = f"http://127.0.0.1:{port}"

    # Wait for readiness (/readyz or /health)
    start_time = time.time()
    ready = False
    while time.time() - start_time < 30.0:
        if proc.poll() is not None:
            break
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.5)

    if not ready:
        proc.terminate()
        proc.wait(timeout=5)
        log_file.close()
        raise RuntimeError(f"API server failed to start within timeout. Check logs at {log_file_path}")

    yield base_url

    # Teardown
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    log_file.close()


@pytest.fixture
def api_client(api_server):
    """Provide an HTTP client pointing to the running API server."""
    with httpx.Client(base_url=api_server, timeout=15.0) as client:
        yield client
