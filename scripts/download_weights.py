"""Download the numbered DATA304 weights using only the Python standard library."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "inference_steps"
MINIMAL = {"07_fusion.zip", "10_matcher.npz"}


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]


def transfer(url, part, size):
    start = part.stat().st_size if part.exists() else 0
    if start == size:
        return
    headers = {"Range": f"bytes={start}-"} if start else {}
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if response.headers.get_content_type() == "text/html":
            raise ValueError("Drive returned a web page. Check sharing or download quota.")
        if response.status == 206:
            expected = f"bytes {start}-{size - 1}/{size}"
            if response.headers.get("Content-Range") != expected:
                raise ValueError("Unexpected download range")
        elif response.status == 200:
            start = 0  # Server ignored Range. Restart without appending duplicate bytes.
        else:
            raise ValueError(f"Unexpected HTTP status {response.status}")
        length = response.headers.get("Content-Length")
        if length and int(length) != size - start:
            raise ValueError("Unexpected file size")
        done = start
        last = -1
        with part.open("ab" if start else "wb") as out:
            while chunk := response.read(1024 * 1024):
                done += len(chunk)
                if done > size:
                    raise ValueError("Download exceeds expected size")
                out.write(chunk)
                percent = 100 * done // size
                if percent // 5 != last:
                    print(f"{part.stem} {percent}%", flush=True)
                    last = percent // 5
        if done != size:
            raise ConnectionError("Incomplete download")


def fetch(path, spec, file_id):
    if path.exists():
        if not valid(path, spec):
            raise ValueError(f"Existing file failed verification. Move it aside first: {path}")
        print("Verified, skipping", path.name, flush=True)
        return
    part = path.with_name(path.name + ".part")
    url = f"https://drive.usercontent.google.com/download?export=download&id={file_id}&confirm=t"
    for attempt in range(4):
        try:
            transfer(url, part, spec["bytes"])
            break
        except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                raise
            print(f"Retrying {path.name}: {exc}", flush=True)
            time.sleep(2 ** (attempt + 1))
    if not valid(part, spec):
        raise ValueError(f"SHA-256 mismatch. Move {part} aside and retry.")
    part.replace(path)
    print("Verified", path.name, flush=True)


def download(weights, minimal=False):
    manifest = json.loads((STEPS / "weights.json").read_text("utf8"))
    ids = json.loads((STEPS / "drive_ids.json").read_text("utf8"))
    weights.mkdir(parents=True, exist_ok=True)
    for name, spec in manifest.items():
        if minimal and name not in MINIMAL:
            continue
        fetch(weights / name, spec, ids[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimal", action="store_true", help="Only download files 07 and 10")
    parser.add_argument("--weights", type=Path, default=ROOT.parent / "Drive_Weight")
    args = parser.parse_args()
    try:
        download(args.weights, args.minimal)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.exit(1, f"Download failed: {exc}\n")
