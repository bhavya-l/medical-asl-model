"""Download selected files from the ASL Citizen archive using HTTP ranges."""
import binascii
import struct
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from .common import read_json, write_json

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"


class RemoteZip:
    def __init__(self, cache):
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.etag = None
        self.size = None
        self._range(0, 0)
        index_path = self.cache / "archive_index.json"
        cached = read_json(index_path) if index_path.exists() else {}
        if (cached.get("url"), cached.get("bytes"), cached.get("etag")) == (URL, self.size, self.etag):
            self.entries = cached["entries"]
        else:
            self.entries = self._index()
            write_json(index_path, {"url": URL, "bytes": self.size, "etag": self.etag, "entries": self.entries})

    def _range(self, start, end):
        # Check the range response before reading the body so we avoid a full download.
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if self.etag:
            headers["If-Match"] = self.etag
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=60) as r:
                    expected = f"bytes {start}-{end}/"
                    content_range = r.headers.get("Content-Range", "")
                    if r.status != 206 or not content_range.startswith(expected):
                        raise RuntimeError(f"Server did not honor exact Range: {r.status}, {content_range!r}")
                    total = int(content_range.split("/")[-1])
                    etag = r.headers.get("ETag")
                    if self.size is not None and total != self.size:
                        raise RuntimeError("Archive length changed during retrieval")
                    if self.etag is not None and etag != self.etag:
                        raise RuntimeError("Archive ETag changed during retrieval")
                    self.size, self.etag = total, etag
                    body = r.read(end - start + 2)
                    if len(body) != end - start + 1:
                        raise RuntimeError("Truncated or oversized byte-range response")
                    return body
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def _index(self):
        start = max(0, self.size - 131072)
        tail = self._range(start, self.size - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError("ZIP end-of-central-directory missing")
        values = struct.unpack_from("<4s4H2IH", tail, eocd)
        count, cd_size = values[4], values[5]
        zip64 = tail.rfind(b"PK\x06\x06", 0, eocd)
        if zip64 >= 0:
            z = struct.unpack_from("<4sQ2H2I4Q", tail, zip64)
            count, cd_size = z[7], z[8]
            cd_end = start + zip64
        else:
            cd_end = start + eocd
        # Use the directory end and size to find its actual start in the archive.
        cd_start = cd_end - cd_size
        if not 0 < cd_size < 128 * 1024 * 1024:
            raise RuntimeError(f"Unexpected central directory size: {cd_size}")
        data = self._range(cd_start, cd_end - 1)
        entries = {}
        pos = 0
        while pos < len(data):
            h = struct.unpack_from("<4s6H3I5H2I", data, pos)
            if h[0] != b"PK\x01\x02":
                raise RuntimeError(f"Bad central directory header at {pos}")
            flag, compression, crc, compressed, size = h[3], h[4], h[7], h[8], h[9]
            n, x, c, offset = h[10], h[11], h[12], h[16]
            name = data[pos + 46:pos + 46 + n].decode("utf-8" if flag & 2048 else "cp437")
            extra = data[pos + 46 + n:pos + 46 + n + x]
            p = 0
            while p + 4 <= len(extra):
                key, length = struct.unpack_from("<HH", extra, p)
                block = extra[p + 4:p + 4 + length]
                if key == 1:
                    q = 0
                    if size == 0xFFFFFFFF:
                        size = struct.unpack_from("<Q", block, q)[0]
                        q += 8
                    if compressed == 0xFFFFFFFF:
                        compressed = struct.unpack_from("<Q", block, q)[0]
                        q += 8
                    if offset == 0xFFFFFFFF:
                        offset = struct.unpack_from("<Q", block, q)[0]
                p += 4 + length
            if name in entries:
                raise RuntimeError("Duplicate archive member: " + name)
            entries[name] = {"offset": offset, "compressed": compressed,
                             "size": size, "crc32": crc, "compression": compression}
            pos += 46 + n + x + c
        if len(entries) != count:
            raise RuntimeError("Central directory entry count mismatch")
        return entries

    def member(self, name, destination):
        destination = Path(destination)
        entry = self.entries[name]
        if destination.exists():
            body = destination.read_bytes()
            if len(body) == entry["size"] and binascii.crc32(body) == entry["crc32"]:
                return

        h = self._range(entry["offset"], entry["offset"] + 29)
        if h[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Invalid local ZIP offset for {name}: {entry['offset']}")
        n, x = struct.unpack_from("<HH", h, 26)
        first = entry["offset"] + 30 + n + x
        compressed = self._range(first, first + entry["compressed"] - 1)
        if entry["compression"] == 8:
            body = zlib.decompress(compressed, -15)
        elif entry["compression"] == 0:
            body = compressed
        else:
            raise RuntimeError("Unsupported ZIP compression")
        if len(body) != entry["size"] or binascii.crc32(body) != entry["crc32"]:
            raise RuntimeError(f"Source size/CRC mismatch: {name}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_name(destination.name + ".partial")
        temp.write_bytes(body)
        temp.replace(destination)
