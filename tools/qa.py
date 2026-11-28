"""Run build, lint, unit/integration/regression, sanitizer and experiment QA."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from build import command, native_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns3-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_files = sorted(
        [
            *root.glob("src/*.cpp"),
            *root.glob("include/hetnet/*.hpp"),
            *root.glob("python/hetnet/*.py"),
            *root.glob("tools/*.py"),
            *root.glob("tests/*.*"),
            *root.glob("configs/*.json"),
            root / "CMakeLists.txt",
            root / "pyproject.toml",
        ]
    )
    manifest = {
        "python": sys.version,
        "platform": platform.platform(),
        "stages": [],
        "versions": {
            name: importlib.metadata.version(name) for name in ("numpy", "gymnasium", "torch", "pytest", "ruff")
        },
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
    }

    def run(name, argv, env=None, timeout=600):
        print("QA:", name, flush=True)
        start = time.monotonic()
        result = subprocess.run(
            argv, cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout
        )
        (output / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        manifest["stages"].append(
            {"name": name, "command": argv, "exit_code": result.returncode, "seconds": time.monotonic() - start}
        )
        if result.returncode:
            raise RuntimeError(f"{name} failed; see {output / (name + '.log')}")

    py = sys.executable
    try:
        run("lint", [py, "-m", "ruff", "check", "python", "tests", "tools"])
        run("format", [py, "-m", "ruff", "format", "--check", "python", "tests", "tools"])
        run("build", [py, "tools/build.py", "--ns3-root", str(args.ns3_root)])
        run("cpp", command(["ctest", "--test-dir", native_path(root / "build/native"), "--output-on-failure"]))
        run("python", [py, "-m", "pytest", "-q", "--junitxml=" + str(output / "pytest.xml")])
        run(
            "sanitize-build",
            [py, "tools/build.py", "--ns3-root", str(args.ns3_root), "--build-dir", "build/sanitize", "--sanitize"],
        )
        run(
            "sanitize-cpp",
            command(["ctest", "--test-dir", native_path(root / "build/sanitize"), "--output-on-failure"]),
        )
        environment = dict(os.environ, HETNET_BINARY=str(root / "build/sanitize/hetnet"))
        run(
            "sanitize-python",
            [py, "-m", "pytest", "-q", "--junitxml=" + str(output / "pytest-sanitize.xml")],
            environment,
        )
        for sbs in (40, 50):
            config = output / f"scale-{sbs}.json"
            config.write_text(
                json.dumps({"sbs": sbs, "ues": 150, "duration": 8, "warmup": 3, "wakeDelay": 2, "split": "test"}),
                encoding="utf-8",
            )
            run(
                f"scale-{sbs}",
                [
                    py,
                    "-m",
                    "hetnet.compare",
                    "--config",
                    str(config),
                    "--output",
                    str(output / f"scale-{sbs}"),
                    "--seeds",
                    "12345",
                    "12346",
                    "12347",
                ],
            )
        run(
            "training-cli",
            [
                py,
                "-m",
                "hetnet.train",
                "--config",
                "configs/smoke.json",
                "--episodes",
                "5",
                "--output",
                str(output / "training"),
            ],
        )
        run(
            "evaluation-cli",
            [
                py,
                "-m",
                "hetnet.evaluate",
                "--config",
                "configs/smoke-test.json",
                "--checkpoint",
                str(output / "training/policy.pt"),
                "--output",
                str(output / "evaluation"),
                "--seeds",
                "54321",
                "54322",
            ],
        )
        provenance = json.loads((root / "reference/provenance.json").read_text(encoding="utf-8"))
        for record in provenance:
            if hashlib.sha256((root / record["archive"]).read_bytes()).hexdigest() != record["sha256"]:
                raise RuntimeError("Original submission hash mismatch")
        manifest["passed"] = True
    except Exception as error:
        manifest["passed"] = False
        manifest["error"] = str(error)
        raise
    finally:
        manifest["scope"] = "software QA; not physical LTE validation, exhaustive proof or policy-quality evidence"
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("QA passed:", output / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
