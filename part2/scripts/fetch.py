"""Resumable parallel range downloader with a chunk state file.

S3/CDN endpoints throttle a single HTTP connection to ~10-20 KB/s here, while 16-20
parallel ranges reach several MB/s. Completed chunks are recorded in `<out>.chunks`,
so an interrupted download resumes instead of restarting.

Usage: python -u scripts/fetch.py URL OUT [--threads 16] [--chunk-mb 8]
"""
import argparse
import os
import threading
import time
import urllib.request

STATE_SUFFIX = ".chunks"


def fetch_range(url, start, end, fh, lock, retries=8):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} != {end - start + 1}")
            with lock:
                fh.seek(start)
                fh.write(data)
                fh.flush()
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"chunk {start}-{end} failed: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    total = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(args.url, method="HEAD")
            total = int(urllib.request.urlopen(req, timeout=30).headers["Content-Length"])
            break
        except Exception as e:  # noqa: BLE001
            print(f"HEAD retry {attempt + 1}: {repr(e)[:80]}", flush=True)
            time.sleep(3 * (attempt + 1))
    if total is None:
        raise SystemExit("cannot determine remote size")

    chunk = args.chunk_mb * 1024 * 1024
    starts = list(range(0, total, chunk))
    state_path = args.out + STATE_SUFFIX
    done = set()
    if os.path.exists(state_path):
        with open(state_path) as f:
            done = {int(x) for x in f.read().split() if x.isdigit()}

    if os.path.exists(args.out) and os.path.getsize(args.out) != total:
        print(f"discarding partial {args.out}", flush=True)
        os.remove(args.out)
        if os.path.exists(state_path):
            os.remove(state_path)
        done = set()

    mode = "r+b" if os.path.exists(args.out) else "wb"
    fh = open(args.out, mode)
    fh.truncate(total)

    queue = [s for s in starts if s not in done]
    total_chunks = len(starts)
    print(f"total {total / 1e6:.1f} MB, {total_chunks} chunks, {len(done)} already done, "
          f"{len(queue)} to fetch", flush=True)

    lock = threading.Lock()
    state_fh = open(state_path, "a")
    counter = [len(done) * chunk]
    t0 = time.time()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                start = queue.pop()
            if start + chunk > total:
                end = total - 1
            else:
                end = start + chunk - 1
            fetch_range(args.url, start, end, fh, lock)
            with lock:
                state_fh.write(f"{start}\n")
                state_fh.flush()
                counter[0] += end - start + 1

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.threads)]
    for t in threads:
        t.start()
    last_report = 0
    while any(t.is_alive() for t in threads):
        time.sleep(2)
        if time.time() - last_report > 5:
            last_report = time.time()
            print(f"{counter[0] / 1e6:7.1f}/{total / 1e6:.1f} MB "
                  f"{counter[0] / (time.time() - t0) / 1e6:.2f} MB/s", flush=True)
    for t in threads:
        t.join()
    state_fh.close()
    fh.close()
    print(f"done {counter[0] / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
