#!/usr/bin/env python3
"""Run build_dataset.py inside a Modal container with API keys injected from local .env and HF token."""

from __future__ import annotations

import os
from pathlib import Path
import modal

app = modal.App("halo-ft-gemma-build-data")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=3.0.0", "huggingface_hub>=0.26.0", "openai>=1.50.0", "requests>=2.32.0")
    .add_local_file(
        str(Path(__file__).with_name("build_dataset.py")),
        remote_path="/root/build_dataset.py",
    )
)


def _load_env_dict() -> dict[str, str]:
    if not modal.is_local():
        return {}
    env_path = Path(__file__).resolve().parents[3] / ".env"
    secrets: dict[str, str] = {}
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k in {"TAVILY_API_KEY", "FIRECRAWL_API_KEY", "NEBIUS_API_KEY", "BASETEN_API_KEY", "OPENROUTER_API_KEY"}:
                secrets[k] = v
    hf_token = os.getenv("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    secrets["HF_TOKEN"] = hf_token
    return secrets


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=1800,
    secrets=[modal.Secret.from_dict(_load_env_dict())],
)
def run_build(hf_user: str = "Thunderbird2410", push: bool = True) -> str:
    import subprocess

    cmd = ["python3", "/root/build_dataset.py", "--hf-user", hf_user]
    if push:
        cmd.append("--push")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"build_dataset.py failed with exit code {proc.returncode}")
    return proc.stdout


@app.local_entrypoint()
def main(hf_user: str = "Thunderbird2410", push: bool = True) -> None:
    out = run_build.remote(hf_user=hf_user, push=push)
    print("=== Modal build_dataset complete ===")
    print(out[-1000:])
