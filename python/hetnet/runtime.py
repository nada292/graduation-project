"""Use an explicit argv and isolated working directory on Linux or Windows/WSL."""

import os
from pathlib import Path


def linux_path(path):
    path = Path(path).resolve()
    return "/mnt/" + path.drive[0].lower() + "/" + path.as_posix()[3:] if os.name == "nt" else str(path)


def launch(binary, work, arguments):
    binary = Path(binary).resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Build the simulator first: {binary}")
    if os.name == "nt":
        return ["wsl", "-d", "Ubuntu", "--cd", linux_path(work), "--exec", linux_path(binary), *arguments]
    return [str(binary), *arguments]
