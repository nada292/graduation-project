"""Download, verify and build pinned NS-3; never reuse an unverified archive."""

import argparse
import hashlib
import os
import subprocess
import tarfile
import urllib.request
from pathlib import Path

VERSION = "3.47"
SHA256 = "8b3adca956c834ea436b915986ab8fd053e90041acae7426895d595aaa3ccc39"
URL = f"https://www.nsnam.org/releases/ns-{VERSION}.tar.bz2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".tools/ns3"))
    parser.add_argument("--archive", type=Path, help="Optional verified local cache")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    archive = args.archive or directory / f"ns-{VERSION}.tar.bz2"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("NS-3 archive checksum mismatch; file preserved for inspection")
    source = directory / f"ns-{VERSION}"
    if not source.exists():
        with tarfile.open(archive) as bundle:
            bundle.extractall(directory, filter="data")
    if os.name == "nt":
        native = "/mnt/" + source.drive[0].lower() + "/" + source.as_posix()[3:]
        prefix = ["wsl", "-d", "Ubuntu", "--cd", native, "--exec", "python3", "ns3"]
    else:
        prefix = ["python3", str(source / "ns3")]
    subprocess.run(
        prefix
        + [
            "configure",
            "--enable-modules=core,network,mobility",
            "--disable-tests",
            "--disable-examples",
            "--build-profile=optimized",
        ],
        cwd=source,
        check=True,
    )
    subprocess.run(prefix + ["build", "-j", "3"], cwd=source, check=True)
    print(source)


if __name__ == "__main__":
    main()
