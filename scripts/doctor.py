"""Standalone wrapper to run SpeakOn environment diagnostics."""

import sys

from app.cli.doctor import main

if __name__ == "__main__":
    raise SystemExit(main(skip_docker_gpu="--skip-docker-gpu" in sys.argv[1:]))
