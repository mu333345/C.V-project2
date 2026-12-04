"""Install wheels from PyPI's *simple* index (the JSON API is unusably slow here).

The per-package `pypi.org/pypi/<name>/json` endpoint takes >30 s for large projects, while
`pypi.org/simple/<name>/` (gzip) answers in <1 s. `pip` itself hangs, so this script resolves
wheels itself, downloads with parallel range requests and unpacks them into site-packages.

    python scripts/install_simple.py numpy scipy pandas ...
    python scripts/install_simple.py --list               # show the curated default set
"""
import argparse
import gzip
import io
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import urllib.request
import zipfile

SITE = sysconfig.get_paths()["purelib"]
PLAT = "win_amd64" if platform.system() == "Windows" else "manylinux2014_x86_64"
PY = f"cp{sys.version_info.major}{sys.version_info.minor}"

# Curated set for this project (dependency order); versions are resolved to the newest
# release that still ships a wheel for this interpreter.
DEFAULT = [
    "setuptools", "wheel", "packaging", "typing_extensions",
    "numpy", "pillow", "tqdm", "python-dateutil", "pytz", "tzdata", "six",
    "scipy", "joblib", "threadpoolctl", "pandas", "scikit-learn",
    "opencv-python-headless", "faiss-cpu", "networkx", "lazy-loader", "imageio",
    "tifffile", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing",
    "matplotlib", "scikit-image", "pyyaml", "iniconfig", "pluggy", "pygments", "pytest",
]


def norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def get_index(pkg):
    url = f"https://pypi.org/simple/{norm(pkg)}/"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.pypi.simple.v1+json"})
    with urllib.request.urlopen(req, timeout=40) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
    return json.loads(raw)


def vkey(v):
    return [int(x) if x.isdigit() else 0 for x in re.split(r"[.\-+]", v)[:5]]


def compatible(filename, requires_python=None):
    if not filename.endswith(".whl"):
        return False
    if requires_python:
        m = re.search(r">=\s*(\d+)\.(\d+)", requires_python)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            if (sys.version_info.major, sys.version_info.minor) < (major, minor):
                return False
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        return False
    pytag, abitag, plattag = parts[-3], parts[-2], parts[-1]
    if plattag not in (PLAT, "any"):
        return False
    py_ok = PY in pytag.split(".") or pytag in ("py3", "py2.py3")
    abi_ok = abitag in ("none", "abi3", PY)
    if abitag == "abi3":
        m = re.match(r"cp3(\d+)", pytag)
        py_ok = bool(m) and int(m.group(1)) <= sys.version_info.minor
    return py_ok and abi_ok


def pick(pkg):
    idx = get_index(pkg)
    best = None
    for f in idx["files"]:
        name = f["filename"]
        if not compatible(name, f.get("requires-python")):
            continue
        ver = re.match(rf"^{re.escape(norm(pkg).replace('-', '_'))}-([^-]+)-", name) or \
            re.match(r"^[^-]+-([^-]+)-", name)
        ver = ver.group(1) if ver else "0"
        # normalise PEP440 local versions such as 2.11.0+cu128
        ver = ver.split("+")[0]
        key = vkey(ver)
        if best is None or key > best[0]:
            best = (key, ver, name, f["url"])
    return best


def already(pkg):
    base = norm(pkg).replace("-", "_")
    for entry in os.listdir(SITE):
        if entry.endswith(".dist-info") and norm(entry.split("-")[0]) in (norm(pkg), base):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packages", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wheel-dir", default="wheels/pypi")
    args = ap.parse_args()

    if args.list or not args.packages:
        for p in DEFAULT:
            print(p)
        return

    os.makedirs(args.wheel_dir, exist_ok=True)
    for pkg in args.packages:
        if not args.force and already(pkg):
            print(f"ok   {pkg} (installed)")
            continue
        best = pick(pkg)
        if best is None:
            print(f"MISS {pkg}: no compatible wheel")
            continue
        _, ver, fn, url = best
        dst = os.path.join(args.wheel_dir, fn)
        print(f"==>  {pkg} {ver} -> {fn}", flush=True)

        def usable(path):
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                return False
            try:
                with zipfile.ZipFile(path) as z:
                    return z.testzip() is None
            except Exception:  # noqa: BLE001
                return False

        if not usable(dst):
            for stale in (dst, dst + ".chunks"):
                if os.path.exists(stale):
                    os.remove(stale)
            subprocess.run([sys.executable, "-u", os.path.join("scripts", "fetch.py"), url, dst,
                            "--threads", "8", "--chunk-mb", "2"], check=True)
        with zipfile.ZipFile(dst) as z:
            z.extractall(SITE)
        print(f"     installed {pkg}", flush=True)


if __name__ == "__main__":
    main()
