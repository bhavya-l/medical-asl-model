"""Download the ASL Citizen videos listed in the manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import read_csv
from .prepare import ARCHIVE_CACHE, MANIFEST, VIDEOS
from .source import RemoteZip
from .vocabulary import validate_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--cache", type=Path, default=ARCHIVE_CACHE)
    parser.add_argument("--videos", type=Path, default=VIDEOS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = read_csv(args.manifest)
    validate_manifest(rows)
    archive = RemoteZip(args.cache)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(archive.member, row["archive_member"], args.videos / row["video_file"]): row
                 for row in rows}
        for i, task in enumerate(as_completed(tasks), 1):
            row = tasks[task]
            try:
                task.result()
            except Exception as exc:
                failures += 1
                print(f"Download failed for {row['video_file']}: {exc}", flush=True)
            else:
                print(f"Ready {i}/{len(rows)}: {row['video_file']}", flush=True)
    if failures:
        raise SystemExit(f"{failures} videos could not be downloaded")


if __name__ == "__main__":
    main()
