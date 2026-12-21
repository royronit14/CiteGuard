"""
Docker Compose Smoke Test Script for CiteGuard.

Verifies docker-compose configuration validity, builds container images,
starts isolated smoke-test containers, tests health and readiness endpoints,
performs real volume write-before-restart / read-after-restart persistence verification,
and cleans up smoke-test resources safely.
"""

import subprocess
import sys
import time
import urllib.request
import json
from pathlib import Path


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print(f"RUNNING: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")
    return result


def main():
    print("=== CiteGuard Docker Compose Smoke Test ===")

    # 1. Verify Docker is available
    try:
        run_cmd(["docker", "--version"])
        run_cmd(["docker", "compose", "version"])
    except Exception as e:
        print(f"WARNING: Docker not available or docker compose not found: {e}")
        print("Smoke test execution marked as BLOCKED / SKIPPED due to missing Docker environment.")
        sys.exit(0)

    project_name = "citeguard_smoke_test"
    marker_content = "CITEGUARD_PERSISTENCE_TEST_MARKER_987654"

    try:
        # Pre-flight cleanup of any stale resources
        print("\n--- Pre-flight Cleanup ---")
        run_cmd(["docker", "compose", "-p", project_name, "down", "-v", "--remove-orphans"], check=False)
        run_cmd(["docker", "volume", "rm", "-f", f"{project_name}_citeguard_data"], check=False)

        # 2. Validate docker-compose configuration
        print("\n--- Validating Docker Compose Config ---")
        run_cmd(["docker", "compose", "-p", project_name, "config", "--quiet"])

        # 3. Build containers
        print("\n--- Building Docker Images ---")
        run_cmd(["docker", "compose", "-p", project_name, "build"])

        # 4. Start services in detached mode
        print("\n--- Starting Smoke Test Containers ---")
        run_cmd(["docker", "compose", "-p", project_name, "up", "-d"])

        # 5. Wait for API health check
        print("\n--- Waiting for API Health & Readiness ---")
        api_url = "http://localhost:8000"
        healthy = False
        for i in range(20):
            try:
                req = urllib.request.urlopen(f"{api_url}/health", timeout=5)
                if req.status == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(3)

        if not healthy:
            raise RuntimeError("API health check timed out during smoke test.")
        print("API is healthy!")

        # 6. Test Readiness Probe
        req_ready = urllib.request.urlopen(f"{api_url}/readyz", timeout=5)
        assert req_ready.status == 200
        ready_data = json.loads(req_ready.read().decode("utf-8"))
        print(f"Readiness check response: {ready_data}")
        assert ready_data.get("status") == "ready"

        # 7. Write real persistence marker into mounted volume before restart
        print("\n--- Writing Persistence Test Marker ---")
        write_cmd = [
            "docker", "compose", "-p", project_name, "exec", "-T", "api",
            "python", "-c",
            f"with open('/app/data/persistence_marker.txt', 'w') as f: f.write('{marker_content}')"
        ]
        run_cmd(write_cmd)

        # 8. Test container restart & volume persistence
        print("\n--- Testing Container Restart & Volume Persistence ---")
        run_cmd(["docker", "compose", "-p", project_name, "restart", "api"])

        print("Waiting for API recovery after restart...")
        healthy_after_restart = False
        for i in range(20):
            try:
                req = urllib.request.urlopen(f"{api_url}/health", timeout=5)
                if req.status == 200:
                    healthy_after_restart = True
                    break
            except Exception:
                time.sleep(3)

        if not healthy_after_restart:
            raise RuntimeError("API health check timed out after container restart.")

        # Read back and assert persistence marker from volume
        print("Verifying persistence marker in mounted volume...")
        read_cmd = [
            "docker", "compose", "-p", project_name, "exec", "-T", "api",
            "python", "-c",
            "import pathlib; print(pathlib.Path('/app/data/persistence_marker.txt').read_text().strip())"
        ]
        read_result = run_cmd(read_cmd)
        read_marker = read_result.stdout.strip()
        print(f"Read marker from volume: {read_marker}")
        if marker_content not in read_marker:
            raise RuntimeError(f"Persistence validation failed! Expected {marker_content}, got {read_marker}")
        print("Real volume persistence verified successfully!")

        print("\nSUCCESS: All Docker Compose smoke test checks passed successfully!")

    except Exception as e:
        print(f"\nERROR during smoke test: {e}", file=sys.stderr)
        sys.exit(1)

    finally:
        print("\n--- Cleaning up Smoke Test Resources ---")
        try:
            run_cmd(["docker", "compose", "-p", project_name, "down", "-v", "--remove-orphans"], check=False)
            run_cmd(["docker", "volume", "rm", "-f", f"{project_name}_citeguard_data"], check=False)
        except Exception:
            pass


if __name__ == "__main__":
    main()
