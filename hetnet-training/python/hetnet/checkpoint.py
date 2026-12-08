"""Publish complete episode checkpoints before updating convenience exports."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        json.dump(value, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
        temporary = f.name
    os.replace(temporary, path)


def atomic_copy(source, destination):
    destination = Path(destination)
    with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent, suffix=".tmp", delete=False) as f:
        with Path(source).open("rb") as incoming:
            shutil.copyfileobj(incoming, f)
        f.flush()
        os.fsync(f.fileno())
        temporary = f.name
    os.replace(temporary, destination)


@contextmanager
def training_lock(output):
    # The OS releases this lock even after a killed process; no stale PID lock.
    with (Path(output) / ".training.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt

                if f.seek(0, 2) == 0:
                    f.write(b"0")
                    f.flush()
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Training directory is already in use") from error
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def publish_exports(output, generation):
    # Readers reject a hash mismatch if interrupted between these two aliases.
    atomic_copy(generation / "policy.pt", output / "policy.pt")
    atomic_copy(generation / "training.json", output / "training.json")
    atomic_json(output / "latest.json", {"checkpoint": str(generation.relative_to(output))})


def save_episode(output, agent, feature_names, payload, record):
    output = Path(output)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    name = f"episode-{record['episodes']:06d}"
    generation = checkpoints / name
    if generation.exists():
        raise FileExistsError(generation)
    temporary = Path(tempfile.mkdtemp(prefix="." + name + "-", dir=checkpoints))
    with (temporary / "state.pt").open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    agent.save(temporary / "policy.pt", feature_names)
    record = dict(record, checkpoint_sha256=sha256(temporary / "policy.pt"))
    atomic_json(temporary / "training.json", record)
    atomic_json(
        temporary / "checkpoint.json",
        {
            "format": 1,
            "episodes": record["episodes"],
            "sha256": {name: sha256(temporary / name) for name in ("state.pt", "policy.pt", "training.json")},
        },
    )
    # A directory appears under its final name only when the whole episode is ready.
    os.replace(temporary, generation)
    publish_exports(output, generation)
    return record


def load_latest(output):
    output = Path(output)
    checkpoints = output / "checkpoints"
    generations = sorted(p for p in checkpoints.glob("episode-*") if re.fullmatch(r"episode-\d{6}", p.name))
    if not generations:
        raise ValueError("No completed episode checkpoint; start a fresh run directory")
    generation = generations[-1]
    if generation.resolve().parent != checkpoints.resolve():
        raise ValueError("Checkpoint directory escapes the run")
    manifest = json.loads((generation / "checkpoint.json").read_text(encoding="utf-8"))
    if manifest["format"] != 1 or manifest["episodes"] != int(generation.name.split("-")[1]):
        raise ValueError("Invalid episode checkpoint manifest")
    for name in ("state.pt", "policy.pt", "training.json"):
        if sha256(generation / name) != manifest["sha256"][name]:
            raise ValueError("Episode checkpoint hash mismatch: " + name)
    record = json.loads((generation / "training.json").read_text(encoding="utf-8"))
    payload = torch.load(generation / "state.pt", map_location="cpu", weights_only=True)
    if payload["format"] != 1 or record["episodes"] != manifest["episodes"]:
        raise ValueError("Episode checkpoint format mismatch")
    if payload["completed_episodes"] != record["episodes"]:
        raise ValueError("Episode checkpoint counter mismatch")
    return payload, record, generation
