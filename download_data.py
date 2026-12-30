"""Download the PHM 2016 challenge files, verify their checksums and unpack them.

    python download_data.py --data data

A zip file already present in the data folder is verified and not downloaded again.
"""
import argparse
import csv
import hashlib
import http.client
import time
import urllib.request
import zipfile
from pathlib import Path

SOURCES = Path(__file__).resolve().parent / "config" / "data_files.csv"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(url, target, attempts=4, wait=60):
    """Save url to target. The archive limits the request rate, so a refused request waits."""
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                target.write_bytes(response.read())
            return
        except (OSError, http.client.HTTPException) as error:
            if attempt == attempts:
                raise SystemExit(f"Could not download {target.name} ({error}). Open the address in "
                                 f"config/data_files.csv in a browser, save the file in "
                                 f"{target.parent} and run this command again.")
            print(f"{target.name}: {error}. Trying again in {wait * attempt} s.", flush=True)
            time.sleep(wait * attempt)


def fetch(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(SOURCES, newline="", encoding="utf-8") as handle:
        sources = list(csv.DictReader(handle))
    for source in sources:
        target = folder / source["file"]
        if not target.exists():
            download(source["url"], target)
        if sha256(target) != source["sha256"]:
            raise SystemExit(f"{target} does not match its SHA-256 checksum. Delete it and run "
                             "this command again.")
        with zipfile.ZipFile(target) as archive:
            archive.extractall(folder)
        print(f"{target.name}: checksum verified, unpacked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="folder for the challenge files")
    fetch(parser.parse_args().data)
