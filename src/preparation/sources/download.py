"""Explicit corpus downloads, pinned manifests and reusable completed assets."""
import json
import re
import time
from pathlib import Path, PurePosixPath
import urllib.parse
import urllib.request
import urllib.error

from ..state import ConfigurationError, digest, save
from . import file_sha256
from .statpearls import ARCHIVE_URL


def _json(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def download(source, output, *, revision="main", url=None, timeout=120, retries=5):
    output = Path(output).resolve()
    manifest = output / "download_manifest.json"
    request = {"source": source, "revision": revision, "url": url}
    if manifest.is_file():
        state = json.loads(manifest.read_bytes())
        if state["request"] != request:
            raise ConfigurationError("Download configuration changed; use a new output directory")
    elif source == "textbooks":
        if url:
            raise ConfigurationError("Textbooks downloads use the pinned MedRAG dataset repository")
        info = _json("https://huggingface.co/api/datasets/MedRAG/textbooks/revision/" +
                     urllib.parse.quote(revision, safe=""), timeout)
        commit = info["sha"]
        files = [item["rfilename"] for item in info["siblings"]
                 if item["rfilename"].startswith("chunk/") and item["rfilename"].endswith(".jsonl")]
        if not files:
            raise ConfigurationError("MedRAG dataset contains no textbook JSONL files")
        state = {"status": "downloading", "request": request, "version": commit,
                 "assets": [{"path": name, "url": "https://huggingface.co/datasets/MedRAG/textbooks/resolve/" +
                             commit + "/" + urllib.parse.quote(name, safe="/")} for name in sorted(files)]}
    elif source == "statpearls":
        address = url or ARCHIVE_URL
        if not address.startswith("https://ftp.ncbi.nlm.nih.gov/"):
            raise ConfigurationError("Automatic StatPearls download requires an official NCBI FTP HTTPS URL")
        with urllib.request.urlopen(urllib.request.Request(address, method="HEAD"), timeout=timeout) as response:
            version = {k: response.headers.get(k) for k in ("Last-Modified", "ETag", "Content-Length")}
        state = {"status": "downloading", "request": request, "version": digest(version),
                 "assets": [{"path": "statpearls.tar.gz", "url": address, "remote_version": version}]}
    else:
        raise ConfigurationError("Download source must be textbooks or statpearls")
    save(manifest, state)
    for asset in state["assets"]:
        path = PurePosixPath(asset["path"])
        if path.is_absolute() or ".." in path.parts or "\\" in asset["path"]:
            raise ConfigurationError("Invalid corpus download path")
        target = output.joinpath(*path.parts)
        if asset.get("sha256"):
            if not target.is_file() or file_sha256(target) != asset["sha256"]:
                raise ConfigurationError("Downloaded corpus hash mismatch: " + asset["path"])
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".part")
        for attempt in range(retries + 1):
            try:
                while True:
                    offset = temporary.stat().st_size if temporary.exists() else 0
                    remote = asset.get("remote_version", {})
                    expected = int(remote["Content-Length"]) if remote.get("Content-Length") else None
                    if expected is not None and offset == expected:
                        break
                    # Bounded ranges avoid one multi-gigabyte connection and resume from disk.
                    end = min(offset + 8 * 1024 * 1024, expected) - 1 if expected else None
                    headers = {"Range": f"bytes={offset}-{end if end is not None else ''}"} if offset or expected else {}
                    if offset and (remote.get("ETag") or remote.get("Last-Modified")):
                        headers["If-Range"] = remote.get("ETag") or remote["Last-Modified"]
                    request_url = urllib.request.Request(asset["url"], headers=headers) if headers else asset["url"]
                    with urllib.request.urlopen(request_url, timeout=timeout) as response:
                        content_range = response.headers.get("Content-Range", "")
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                        partial = getattr(response, "status", 200) == 206
                        if partial and (not match or int(match[1]) != offset):
                            raise ConfigurationError("Unexpected corpus download range")
                        length = response.headers.get("Content-Length")
                        total = int(match[3]) if partial else int(length) if length else None
                        if remote:
                            actual = {k: str(total) if k == "Content-Length" and total is not None else response.headers.get(k)
                                      for k in remote}
                            if actual != remote:
                                raise ConfigurationError("StatPearls archive changed during download; use a new snapshot directory")
                        with temporary.open("ab" if partial else "wb") as stream:
                            for block in iter(lambda: response.read(256 * 1024), b""):
                                stream.write(block)
                    expected_end = int(match[2]) + 1 if partial else total
                    if expected_end is not None and temporary.stat().st_size != expected_end:
                        raise OSError("Incomplete corpus download: " + asset["path"])
                    if not partial or temporary.stat().st_size == total:
                        break
                break
            except (OSError, EOFError) as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
                    raise
                if attempt == retries:
                    raise
                time.sleep(min(2 ** attempt, 30))
        temporary.replace(target)
        asset.update(sha256=file_sha256(target), bytes=target.stat().st_size)
        save(manifest, state)
    state["status"] = "complete"
    save(manifest, state)
    return state
