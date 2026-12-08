"""Build on Linux, or use Ubuntu WSL from Windows."""

import argparse
import os
import subprocess
from pathlib import Path


def native_path(path):
    path = Path(path).resolve()
    if os.name == "nt":
        return "/mnt/" + path.drive[0].lower() + "/" + path.as_posix()[3:]
    return str(path)


def command(argv):
    return ["wsl", "-d", "Ubuntu", "--exec", *argv] if os.name == "nt" else argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ns3-root", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, default=Path("build/native"))
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        command(
            [
                "cmake",
                "-G",
                "Ninja",
                "-S",
                native_path(root),
                "-B",
                native_path(args.build_dir),
                "-DNS3_ROOT=" + native_path(args.ns3_root),
                "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                "-DHETNET_SANITIZERS=" + ("ON" if args.sanitize else "OFF"),
            ]
        ),
        check=True,
    )
    subprocess.run(command(["cmake", "--build", native_path(args.build_dir), "--parallel", "3"]), check=True)


if __name__ == "__main__":
    main()
