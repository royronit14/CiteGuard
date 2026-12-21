"""
CiteGuard System Acceptance Test (SAT) Runner.
"""

import sys
import subprocess
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="CiteGuard System Acceptance Test Harness")
    parser.add_argument(
        "--profile",
        choices=["core", "live", "recovery", "ui", "all"],
        default="core",
        help="Test profile to execute",
    )
    args = parser.parse_args()

    print(f"=== CiteGuard System Acceptance Test Runner (Profile: {args.profile}) ===")

    test_path = "tests/system/"
    pytest_args = [test_path, "-v", "--tb=short"]

    if args.profile == "core":
        pytest_args.extend(["-m", "not live"])
    elif args.profile == "live":
        pytest_args.extend(["-m", "live"])
    elif args.profile == "recovery":
        pytest_args.extend(["-k", "recovery"])
    elif args.profile == "ui":
        pytest_args.extend(["-k", "ui"])
    elif args.profile == "all":
        pass

    # Pre-import faiss before pytest plugins initialize (prevents Windows _swigfaiss DLL init 0xc0000008)
    cmd = [
        sys.executable,
        "-c",
        "import faiss, pytest, sys; sys.exit(pytest.main(sys.argv[1:]))",
        *pytest_args,
    ]
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
