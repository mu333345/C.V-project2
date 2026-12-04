"""Parallel chunked downloader for the VisA archive (single connections are throttled by S3).

Usage:
    python scripts/download_visa.py --out data/VisA_20220922.tar --threads 16
"""
import argparse
import os
import threading
import time
import urllib.request

URL = "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
TOTAL = 1_929_840_640  # content-length of VisA_20220922.tar


def chunk_ranges(total, size):
    return [(i, min(i + size, total) - 1) for i in range(0, total, size)]


def fetch_range(url, start, end, fh, lock, counter, retries=5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            with lock:
                fh.seek(start)
                fh.write(data)
                counter[0] += len(data)
            return
        except Exception as e:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            print(f"retry {attempt + 1} for {start}-{end}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/VisA_20220922.tar")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk_mb", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # discover total size if the constant is stale
    req = urllib.request.Request(URL, method="HEAD")
    total = int(urllib.request.urlopen(req, timeout=30).headers["Content-Length"])

    if os.path.exists(args.out) and os.path.getsize(args.out) == total:
        print("already downloaded")
        return

    with open(args.out, "wb") as fh:
        fh.truncate(total)

    ranges = chunk_ranges(total, args.chunk_mb * 1024 * 1024)
    lock = threading.Lock()
    counter = [0]
    t0 = time.time()

    def worker(queue):
        while True:
            with lock:
                if not queue:
                    return
                start, end = queue.pop()
            fetch_range(URL, start, end, fh, lock, counter)

    queue = list(ranges)
    threads = [threading.Thread(target=worker, args=(queue,), daemon=True) for _ in range(args.threads)]
    for t in threads:
        t.start()

    while any(t.is_alive() for t in threads):
        time.sleep(3)
        done = counter[0] / 1e6
        print(f"{done:7.1f} / {total / 1e6:.1f} MB  {done / (time.time() - t0):.2f} MB/s", flush=True)

    for t in threads:
        t.join()
    print(f"done: {counter[0] / 1e6:.1f} MB in {time.time() - t0:.1f}s")
    if counter[0] != total:
        raise SystemExit("incomplete download")


if __name__ == "__main__":
    main()
