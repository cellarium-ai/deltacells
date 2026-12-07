# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
Compare the speed of the code in this working tree with that of another git revision, on the hot paths that
``bench_hot_paths.py`` times.

    python benchmarks/compare_versions.py DATASET [--base main] [--rounds 6] [--repeats 7]

The files of the base revision are exported into a temporary directory with ``git archive`` (which only reads the repository:
nothing in it changes), and its C extension is built there (a few seconds; it needs what building the package needs). The working tree is used as it is, uncommitted changes included, with the C extension that is
built in ``src/`` (rebuild it first if ``_core.c`` changed: ``pip install -e .`` or ``python setup.py build_ext --inplace``).

The two versions then run ``bench_hot_paths.py`` (from this working tree) alternately, ``--rounds`` times each, each run in a
fresh process with ``PYTHONPATH`` pointing at its ``src``. Alternating in one session is what makes a difference of a few
percent visible: the same code can be several percent faster or slower in another session, on a machine that is busier or
cooler. Run it on an otherwise idle machine.

For each path, the table shows the median time of each version, their ratio, the spread of each version (max - min over the
rounds, as a percentage of its median), and ``p``: the one-sided p-value of an exact Mann-Whitney test that this tree is slower
(or, when its median is lower, faster) than the base. A path with ``p < 0.01`` is flagged ``SLOWER`` or ``faster``. With
about ten paths, identical code still gets a flag in roughly one comparison in ten, so a flag means: run the comparison again.
A real difference is flagged again; a chance one is not.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "bench_hot_paths.py")


def _git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout.strip()


def _export(repo: str, rev: str, dest: str) -> None:
    """Write the files of ``rev`` to ``dest``, with ``git archive`` (read-only: it changes nothing in the repository)."""
    archive = subprocess.run(
        ["git", "-C", repo, "archive", "--format=tar", rev], check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if hasattr(tarfile, "data_filter"):  # Python >= 3.10.12: refuse members that would land outside dest
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover
            tar.extractall(dest)


def _run(src: str, dataset: str, repeats: int) -> dict[str, float]:
    """One run of ``bench_hot_paths.py`` with the package in ``src``: seconds per call, by path."""
    env = dict(os.environ, PYTHONPATH=src)
    cmd = [sys.executable, SCRIPT, dataset, "--json", "--repeats", str(repeats)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"bench_hot_paths.py failed with the package in {src}:\n{proc.stderr[-3000:]}")
    result = json.loads(proc.stdout)
    if not os.path.realpath(result["module"]).startswith(os.path.realpath(src) + os.sep):
        raise RuntimeError(f"the run meant for {src} imported deltacells from {result['module']}")
    return result["seconds"]


def _check_built(src: str) -> None:
    """Raise if the C extension in ``src`` is missing, and warn if it is older than ``_core.c``."""
    pkg = os.path.join(src, "deltacells")
    built = [f for f in os.listdir(pkg) if f.startswith("_core.") and f.endswith((".so", ".pyd"))]
    if not built:
        raise RuntimeError(f"no C extension in {pkg}: build it with `python setup.py build_ext --inplace`")
    if os.path.getmtime(os.path.join(pkg, "_core.c")) > min(os.path.getmtime(os.path.join(pkg, f)) for f in built):
        print(f"warning: {pkg}/_core.c is newer than the built extension; rebuild it to time the current C code")


def _format(s: float) -> str:
    return f"{s * 1e6:.2f} us" if s < 1e-3 else f"{s * 1e3:.2f} ms"


def _report(base: list[dict[str, float]], this: list[dict[str, float]]) -> None:
    from scipy.stats import mannwhitneyu

    print(f"{'path':58s} {'base':>11s} {'this tree':>11s} {'ratio':>6s}  {'spread':>9s} {'p':>7s}")
    for name in this[0]:
        if name not in base[0]:
            print(f"{name:58s} {'-':>11s}  (not timed in the base)")
            continue
        b, t = [r[name] for r in base], [r[name] for r in this]
        mb, mt = statistics.median(b), statistics.median(t)
        slower = mt >= mb
        p = mannwhitneyu(t, b, alternative="greater" if slower else "less", method="exact").pvalue
        flag = ("SLOWER" if slower else "faster") if p < 0.01 else ""
        spread = f"{(max(b) - min(b)) / mb:.0%}/{(max(t) - min(t)) / mt:.0%}"
        print(f"{name:58s} {_format(mb):>11s} {_format(mt):>11s} {mt / mb:6.3f}  {spread:>9s} {p:7.4f}  {flag}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="A local dataset with at least 3 tiles (make benchmark makes one).")
    parser.add_argument("--base", default="main", help="The git revision to compare with (default: main).")
    parser.add_argument("--rounds", type=int, default=6, help="Runs of each version, alternating (default: 6).")
    parser.add_argument("--repeats", type=int, default=7, help="Timed loops per path in each run (default: 7).")
    args = parser.parse_args(argv)

    repo = _git(HERE, "rev-parse", "--show-toplevel")
    this_src = os.path.join(repo, "src")
    _check_built(this_src)
    base_rev = _git(repo, "rev-parse", "--short", args.base)
    print(f"base: {args.base} ({base_rev}); this tree: {repo} ({_git(repo, 'rev-parse', '--short', 'HEAD')} + changes)")
    print(f"dataset: {args.dataset}; {args.rounds} alternating rounds of {args.repeats} repeats each\n")

    runs: dict[str, list[dict[str, float]]] = {"base": [], "this": []}
    with tempfile.TemporaryDirectory(prefix="deltacells_compare_") as tmp:
        base_dir = os.path.join(tmp, "base")
        _export(repo, base_rev, base_dir)
        build = [sys.executable, "setup.py", "-q", "build_ext", "--inplace"]
        proc = subprocess.run(build, cwd=base_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"building {args.base} failed:\n{proc.stderr[-3000:]}")
        sources = {"base": os.path.join(base_dir, "src"), "this": this_src}
        for r in range(args.rounds):
            for version in ("base", "this") if r % 2 == 0 else ("this", "base"):
                runs[version].append(_run(sources[version], args.dataset, args.repeats))
    _report(runs["base"], runs["this"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
