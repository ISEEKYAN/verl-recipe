#!/usr/bin/env python3
"""Build-time tooling for the pinned DS4 multi-architecture image."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import shutil
import site
import subprocess
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_wheel(args: argparse.Namespace) -> None:
    root = f"https://wheels.vllm.ai/{args.commit}/{args.variant}/vllm/"
    with urllib.request.urlopen(root + "metadata.json") as response:
        items = json.load(response)
    machine = os.uname().machine
    matches = [
        item
        for item in items
        if item.get("package_name") == "vllm"
        and machine in str(item.get("platform_tag", ""))
    ]
    if len(matches) != 1:
        raise SystemExit(f"expected one {machine} vLLM wheel, got {matches}")
    url = urljoin(root, matches[0]["path"])
    output = Path(args.output) / unquote(urlparse(url).path.rsplit("/", 1)[-1])
    output.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, output)
    actual = sha256(output)
    if actual != args.sha256:
        raise SystemExit(f"vLLM wheel checksum mismatch: {actual} != {args.sha256}")
    write_json(
        Path(args.manifest),
        {
            "schema_version": "ds4-vllm-wheel/v1",
            "commit": args.commit,
            "variant": args.variant,
            "url": url,
            "sha256": actual,
        },
    )
    print(output)


def overlay(args: argparse.Namespace) -> None:
    root, destination = Path(args.repository), Path(args.destination)
    common = [
        "git",
        "-C",
        str(root),
        "diff",
        "--name-only",
        args.base,
        args.fork,
        "--",
        "vllm",
    ]
    changed = subprocess.check_output(
        [*common[:5], "--diff-filter=ACMRTUXB", *common[5:]], text=True
    ).splitlines()
    if not changed:
        raise SystemExit("pinned vLLM overlay is empty")
    for relative in changed:
        source = root / relative
        target = destination / Path(relative).relative_to("vllm")
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        else:
            shutil.copy2(source, target)
    deleted = subprocess.check_output(
        [*common[:5], "--diff-filter=D", *common[5:]], text=True
    ).splitlines()
    for relative in deleted:
        target = destination / Path(relative).relative_to("vllm")
        shutil.rmtree(target) if target.is_dir() else target.unlink(missing_ok=True)
    write_json(
        Path(args.manifest),
        {
            "schema_version": "ds4-vllm-overlay/v1",
            "base_commit": args.base,
            "fork_commit": args.fork,
            "files": changed,
            "deleted_files": deleted,
        },
    )


def manifest(args: argparse.Namespace) -> None:
    import torch

    pins = {
        "recipe": args.recipe,
        "vllm": args.vllm,
        "vllm_wheel": args.vllm_wheel,
        "verl": args.verl,
        "mlite": args.mlite,
        "megatron_core": args.mcore,
        "deepgemm": args.deepgemm,
        "hybridep": args.hybridep,
    }
    for name, value in pins.items():
        if len(value) != 40 or any(char not in "0123456789abcdef" for char in value):
            raise SystemExit(f"{name} is not a full lowercase git commit")
    architectures = {
        "amd64": {
            "deepep": args.deepep_amd64,
            "vllm_wheel_sha256": args.wheel_sha_amd64,
        },
        "arm64": {
            "deepep": args.deepep_arm64,
            "vllm_wheel_sha256": args.wheel_sha_arm64,
        },
    }
    selected = architectures[args.arch]
    if selected["deepep"] != args.deepep:
        raise SystemExit(f"{args.arch} DeepEP selection does not match its pin")
    if selected["vllm_wheel_sha256"] != args.vllm_wheel_sha:
        raise SystemExit(f"{args.arch} vLLM wheel checksum does not match its pin")
    release = {
        "schema_version": "ds4-release/v1",
        "release_id": args.release_id,
        "base_image": {"reference": args.base_reference, "digest": args.base_digest},
        "recipe_repository": args.recipe_repository,
        "commits": pins,
        "architectures": architectures,
    }
    write_json(Path("/opt/ds4/release-manifest.json"), release)

    artifacts = {}
    roots = (Path("/opt/ds4-venv"), Path("/opt/ds4/kernels"), Path("/opt/ds4/overlays"))
    for root in roots:
        for path in sorted(root.rglob("*.so*")):
            if path.is_file():
                artifacts[str(path)] = sha256(path)
    write_json(
        Path("/opt/ds4/image-manifest.json"),
        {
            "schema_version": "ds4-image/v1",
            "release_id": args.release_id,
            "base_image_digest": args.base_digest,
            "commits": {**pins, "deepep": args.deepep},
            "target_arch": args.arch,
            "torch": {
                "version": torch.__version__,
                "cuda": torch.version.cuda,
                "origin": str(Path(torch.__file__).resolve()),
            },
            "deepep_variants": ["nvl4", "nvl8"],
            "vllm_wheel_sha256": args.vllm_wheel_sha,
            "artifacts": artifacts,
        },
    )


def validate(_: argparse.Namespace) -> None:
    import torch

    release_path = Path("/opt/ds4/release-manifest.json")
    image_path = Path("/opt/ds4/image-manifest.json")
    release, image = json.loads(release_path.read_text()), json.loads(image_path.read_text())
    if release["release_id"] != image["release_id"]:
        raise SystemExit("release/image manifest mismatch")
    arch = image["target_arch"]
    expected = release["architectures"][arch]
    if image["commits"]["deepep"] != expected["deepep"]:
        raise SystemExit("selected DeepEP pin does not match release manifest")
    if image["vllm_wheel_sha256"] != expected["vllm_wheel_sha256"]:
        raise SystemExit("selected wheel checksum does not match release manifest")

    venv = Path("/opt/ds4-venv")
    venv_sites = [
        Path(path).resolve()
        for path in site.getsitepackages()
        if Path(path).resolve().is_relative_to(venv)
    ]
    if len(venv_sites) != 1:
        raise SystemExit(f"unexpected venv site-packages: {venv_sites}")
    torch_origin = Path(torch.__file__).resolve()
    if torch_origin.is_relative_to(venv) or not torch.version.cuda:
        raise SystemExit(f"torch must come from NGC system packages: {torch_origin}")
    sites = [
        venv_sites[0],
        Path("/opt/ds4/overlays/deepep-nvl4/site-packages"),
        Path("/opt/ds4/overlays/deepep-nvl8/site-packages"),
    ]
    forbidden = []
    for root in sites:
        for dist in metadata.distributions(path=[str(root)]):
            name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
            if name == "torch" or name.startswith("nvidia-"):
                forbidden.append((name, str(root)))
        for name in ("torch", "nvidia"):
            if (root / name).exists():
                forbidden.append((name, str(root)))
    if forbidden:
        raise SystemExit(f"duplicate CUDA/PyTorch payload: {forbidden}")

    allowed_missing = {
        "libcuda.so.1",
        "libnvidia-ml.so.1",
        "libnvidia-ptxjitcompiler.so.1",
    }
    roots = [venv_sites[0], Path("/opt/ds4/kernels"), Path("/opt/ds4/overlays")]
    objects = {path for root in roots for path in root.rglob("*.so*") if path.is_file()}
    for obj in objects:
        result = subprocess.run(["ldd", str(obj)], text=True, capture_output=True)
        if result.returncode:
            raise SystemExit(f"ldd failed for {obj}: {result.stderr}")
        for line in result.stdout.splitlines():
            if "not found" in line and line.strip().split()[0] not in allowed_missing:
                raise SystemExit(f"unresolved dependency for {obj}: {line}")
            if "/site-packages/nvidia/" in line:
                raise SystemExit(f"duplicate NVIDIA wheel linkage for {obj}: {line}")
    for library in (
        "/opt/ds4/kernels/_vllm_batch_invariant_C.so",
        "/opt/ds4/kernels/ds4_bi_topk.so",
    ):
        torch.ops.load_library(library)
    for path, expected in image["artifacts"].items():
        if sha256(Path(path)) != expected:
            raise SystemExit(f"artifact checksum mismatch: {path}")
    print("DS4_DOCKERFILE6_IMAGE_PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    wheel = commands.add_parser("download-wheel")
    for name in ("commit", "variant", "sha256", "output", "manifest"):
        wheel.add_argument(f"--{name}", required=True)
    wheel.set_defaults(run=download_wheel)
    patch = commands.add_parser("overlay")
    for name in ("repository", "base", "fork", "destination", "manifest"):
        patch.add_argument(f"--{name}", required=True)
    patch.set_defaults(run=overlay)
    release = commands.add_parser("manifest")
    for name in (
        "release-id",
        "arch",
        "base-reference",
        "base-digest",
        "recipe-repository",
        "recipe",
        "vllm",
        "vllm-wheel",
        "vllm-wheel-sha",
        "wheel-sha-amd64",
        "wheel-sha-arm64",
        "verl",
        "mlite",
        "mcore",
        "deepgemm",
        "deepep",
        "deepep-amd64",
        "deepep-arm64",
        "hybridep",
    ):
        release.add_argument(f"--{name}", required=True)
    release.set_defaults(run=manifest)
    commands.add_parser("validate").set_defaults(run=validate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
