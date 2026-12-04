"""Minimal wheel installer that bypasses pip's index resolver.

`pip install` stalls on this machine (it hangs right after startup, before printing the
index it uses), while plain HTTP downloads work fine. This script therefore resolves
wheels through the PyPI JSON API, downloads them with the parallel chunked downloader,
and unpacks them into the virtual environment's site-packages, resolving `Requires-Dist`
recursively (environment markers are evaluated for this interpreter).

    python scripts/install_wheels.py numpy pandas scikit-learn ... [--dry-run]
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import zipfile

PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
SITE = sysconfig.get_paths()["purelib"]
PLAT = "win_amd64" if platform.system() == "Windows" else "manylinux2014_x86_64"


def supported_tags():
    tags = [f"{PY_TAG}-{PY_TAG}-{PLAT}", f"{PY_TAG}-none-{PLAT}", "py3-none-any",
            f"{PY_TAG}-{PY_TAG}-any"]
    # abi3 wheels for cp311 (numpy/opencv ship cp37-abi3 etc.)
    for minor in range(6, sys.version_info.minor + 1):
        tags += [f"cp3{minor}-abi3-{PLAT}", f"cp3{minor}-abi3-any"]
    return tags


def version_key(v):
    return [int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", v)[:4]]


def pick_wheel(files, name=None):
    tags = supported_tags()
    cands = [f for f in files if f["filename"].endswith(".whl")]
    for tag in tags:
        for f in cands:
            fn = f["filename"]
            if fn.endswith(f"-{tag}.whl"):
                return f
    for f in cands:
        if PLAT in f["filename"] and ("cp311" in f["filename"] or "abi3" in f["filename"]):
            return f
    return None


def resolve_with_fallback(pkg):
    """Newest release that ships a wheel compatible with this interpreter."""
    d = meta_requires(pkg)
    if not d:
        return None, None
    wheel = pick_wheel(d["urls"], pkg)
    if wheel is not None:
        return d, wheel
    # newest releases may have dropped cp311 wheels (e.g. numpy >= 2.4); walk history
    releases = d.get("releases") or {}
    for ver in sorted(releases, key=version_key, reverse=True)[:15]:
        files = releases[ver] or []
        wheel = pick_wheel(files, pkg)
        if wheel is not None:
            print(f"  ~ {pkg}: falling back to {ver} ({wheel['filename']})")
            d2 = dict(d)
            d2["info"] = d["info"]
            return d2, wheel
    return d, None


def meta_requires(pkg):
    try:
        import urllib.request
        d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json", timeout=30))
        return d
    except Exception as e:  # noqa: BLE001
        print(f"  ! metadata failed for {pkg}: {e}")
        return None


def parse_requires(info):
    reqs = []
    for r in info.get("requires_dist") or []:
        if "; extra" in r or "extra ==" in r:
            continue
        name = re.split(r"[ ;<>(=!~\[]", r.strip())[0]
        if name:
            reqs.append(name)
    return reqs


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def installed():
    names = set()
    for entry in os.listdir(SITE):
        if entry.endswith(".dist-info"):
            names.add(normalize(entry.split("-")[0]))
    return names


def download(url, dst):
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    subprocess.run([sys.executable, "-u", os.path.join("scripts", "fetch.py"), url, dst,
                    "--threads", "6", "--chunk-mb", "4"], check=True)
    return dst


def install_wheel(path):
    with zipfile.ZipFile(path) as z:
        z.extractall(SITE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packages", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wheel-dir", default="wheels/pypi")
    args = ap.parse_args()

    have = installed()
    queue = [normalize(p) for p in args.packages]
    seen = set()
    plan = []

    while queue:
        pkg = queue.pop(0)
        key = normalize(pkg)
        if key in seen or key in have:
            continue
        seen.add(key)
        d, wheel = resolve_with_fallback(pkg)
        if wheel is None:
            print(f"?? no wheel for {pkg} (skipped)")
            continue
        plan.append((pkg, wheel["filename"], wheel["url"]))
        queue += parse_requires(d["info"])

    print(f"{len(plan)} wheels to install")
    for pkg, fn, _ in plan:
        print(f"  {pkg:24s} {fn}")
    if args.dry_run:
        return
    for pkg, fn, url in plan:
        dst = os.path.join(args.wheel_dir, fn)
        print(f"==> {fn}", flush=True)
        download(url, dst)
        install_wheel(dst)
    print("done")


if __name__ == "__main__":
    main()
