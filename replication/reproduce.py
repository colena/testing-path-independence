"""Check and regenerate the Paper II experiments without changing reference data."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent
# Stable identifiers are script stems. Printed table numbers may change.
# Queue longer runs first when using multiple workers.
PROGRAMS = {
    "experiments": "results.txt",
    "near_drift": "near_drift_results.txt",
    "one_point": "one_point_results.txt",
    "moving_pairs": "moving_pairs_results.txt",
    "shrinking_scales": "shrinking_scales_results.txt",
    "design_experiments": "design_results.txt",
    "efficiency": "efficiency_results.txt",
    "pure_jump_scale": "pure_jump_scale_results.txt",
    "margin_threshold": "margin_threshold_results.txt",
    "lattice_experiments": "lattice_results.txt",
    "gaussian_windows": "gaussian_windows_results.txt",
    "interpolation_experiment": "interpolation_results.txt",
    "block_free": "block_free_results.txt",
    "grid_classification": "grid_classification_results.txt",
    "two_resolutions": "two_resolutions_results.txt",
    "fixed_stride": "fixed_stride_results.txt",
    "six_jumps": "six_jumps_results.txt",
    "diagnostics": "diagnostics.txt",
    "precision_diagnostics": "precision_diagnostics.txt",
    "counter_bounds": "counter_bounds_results.txt",
}


def check_archive():
    """Require a one-to-one correspondence between runs and archived results."""
    checks = {}
    for line in (ROOT / "results.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if name in checks:
            raise ValueError(f"Duplicate checksum for {name}")
        checks[name] = digest
    if len(PROGRAMS) != len(checks) or set(PROGRAMS.values()) != set(checks):
        raise ValueError("The experiment list and results.sha256 disagree")
    for stem, name in PROGRAMS.items():
        if not (ROOT / (stem + ".py")).is_file():
            raise FileNotFoundError(stem + ".py")
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != checks[name]:
            raise ValueError(f"Checksum mismatch for {name}. Restore the reference file.")
    print(f"Verified all {len(checks)} reference files.", flush=True)


def check_tests():
    for args in (["-m", "doctest", "transport_path_test.py"],
                 ["-m", "unittest", "discover"]):
        subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)
    print("Doctest and unit tests passed.", flush=True)


def run_one(stem, folder):
    """Return a short verdict and leave output and diagnostics in the run folder."""
    name = PROGRAMS[stem]
    print(f"RUN    {stem} -> {name}", flush=True)
    out = folder / name
    log = folder / (stem + ".log")
    start = time.monotonic()
    # Capture the short text reports in the parent. The child need not
    # inherit open handles to files in the results directory.
    result = subprocess.run(
        [sys.executable, "-B", stem + ".py"], cwd=ROOT, capture_output=True,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
    )
    for path, data in ((out, result.stdout), (log, result.stderr)):
        with path.open("xb") as stream:
            stream.write(data)
    elapsed = time.monotonic() - start
    prefix = f"{stem} ({elapsed:.1f} s)"
    if result.returncode:
        return False, f"ERROR  {prefix} exited {result.returncode}, see {log.name}"
    reference = (ROOT / name).read_bytes()
    actual = out.read_bytes()
    if actual == reference:
        return True, f"MATCH  {prefix}"
    # Keep all discrepancies, including version strings and last-place changes.
    diff = folder / (stem + ".diff")
    lines = difflib.diff_bytes(difflib.unified_diff, reference.splitlines(True),
                               actual.splitlines(True), b"reference", b"regenerated")
    diff.write_bytes(b"".join(lines))
    return False, f"DIFF   {prefix}, see {diff.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--list", action="store_true", help="list script stems and outputs")
    choice.add_argument("--check", action="store_true",
                        help="verify saved output hashes, doctest and unit tests only")
    choice.add_argument("--only", nargs="+", choices=sorted(PROGRAMS), metavar="STEM",
                        help="regenerate only the specified experiments after checks")
    parser.add_argument("--jobs", type=int, default=1, help="concurrent scripts (default 1)")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced",
                        help="parent directory for a fresh run folder")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.list:
        for name, output in sorted(PROGRAMS.items()):
            print(f"{name:27} {output}")
        return 0
    import numpy as np
    env = f"Python {platform.python_version()}, NumPy {np.__version__}, {platform.platform()}"
    print(env, flush=True)
    check_archive()
    check_tests()
    if args.check:
        return 0
    stems = list(dict.fromkeys(args.only or PROGRAMS))
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=args.output.resolve()))
    print(f"Run directory: {folder}", flush=True)
    matches = 0
    # Keep the short summary in memory while workers run. Write and
    # verify it once all their result files have closed.
    lines = [env]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, name, folder) for name in stems]
        for future in as_completed(futures):
            passed, report = future.result()
            matches += passed
            lines.append(report)
            print(report, flush=True)
    verdict = f"{matches}/{len(stems)} regenerated outputs match byte for byte."
    lines.append(verdict)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    summary = folder / "summary.log"
    with summary.open("xb") as stream:
        stream.write(payload)
    if summary.read_bytes() != payload:
        raise OSError(f"Could not verify the completed summary in {summary}")
    print(verdict)
    return int(matches != len(stems))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Verification failed. {error}")
