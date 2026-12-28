"""Collect archived Research Exploration results into the offline replay bundle (IRIE-research-replay).

The bundle lets someone re-rank and rebuild the report tables without GPUs or models: it stores the
similarity and decision-score matrices that sections 3 and 4 of docs/rewrite_reproduction.md produce.
See docs/replay_bundle.md. Standard library only.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# Paths below the working tree's runs/ folder; they keep the same relative path inside the bundle.
RUNS = [
    *(f"rewrite_study/mechanisms/{b}_per_query.csv" for b in ("clap", "msa", "peav", "caption")),
    "rewrite_study/mechanisms/groups.json",
    "rewrite_study/mechanisms/comparisons.csv",
    "rewrite_study/mechanisms/subgroups.csv",
    "rewrite_study/mechanisms/recovery.csv",
    *(f"rewrite_study/followup/results/{b}_per_query.csv" for b in ("clap", "msa", "peav", "caption")),
    "rewrite_study/followup/results/sensitivity.csv",
    "rewrite_study/followup/results/paired.csv",
    "rewrite_study/followup/results/complementarity.csv",
    "rewrite_study/followup/results/groups.csv",
    "open_comparison/7b_lab_dense_glimmer/per_query.csv",
    "open_comparison/7b_lab_dense_glimmer/results.csv",
    "open_comparison/ablation/oof.npz",
    "open_comparison/ablation/per_query.csv",
    "open_comparison/ablation/vs_7b.csv",
    "open_comparison/ablation/omissions.csv",
    "open_comparison/ablation/hit_count.csv",
]
# Files in runs/rewrite_study/followup/inputs/; they go to inputs/ in the bundle.
INPUTS = ["clap.npz", "msa.npz", "peav.npz", "caption.npz", "caption_audit.csv", "repair_labels.csv"]

README = """# IRIE Research Exploration: offline replay bundle

Archived scores for checking the Research Exploration tables without GPUs or models.
Built with scripts/make_replay_bundle.py; see docs/replay_bundle.md and docs/rewrite_reproduction.md.

Table check (Python standard library):

    python scripts/verify_research.py PATH/TO/IRIE-research-replay

Re-ranking as well (needs NumPy, pandas and the official Task 1 corpus.csv, train/queries.jsonl, train/qrels.csv):

    python scripts/verify_research.py PATH/TO/IRIE-research-replay --audio data/audio
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(runs, out, audit=None, drop_captions=False, make_zip=True):
    runs, out = runs.resolve(), out.resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a location that does not exist yet")
    inputs = runs / "rewrite_study/followup/inputs"
    wanted = [(runs / n, out / "runs" / n) for n in RUNS] + [(inputs / n, out / "inputs" / n) for n in INPUTS]
    missing = [str(src) for src, _ in wanted if not src.is_file()]
    if missing:
        raise SystemExit("Missing files (run the steps in docs/replay_bundle.md first):\n  " + "\n  ".join(missing))
    for src, dst in wanted:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    if drop_captions:
        # hit_count.csv carries the rewritten text of one training post; leave it out of a public copy.
        path = out / "runs/open_comparison/ablation/hit_count.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        keep = [c for c in rows[0] if c != "caption"]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, keep, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if audit:
        (out / "audit").mkdir()
        shutil.copyfile(audit, out / "audit/joint-diff.csv")
    # The reference table rows are whatever the current code produces from the archived scores.
    subprocess.run([sys.executable, "scripts/report_rows.py", "--root", out / "runs", "--out", out / "expected.tex"],
                   check=True, cwd=ROOT)
    (out / "README.md").write_text(README)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    print(f"{len(files) + 1} files in {out}")
    if make_zip:
        print("wrote", shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=ROOT / "runs", help="runs/ folder that holds the study outputs")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "IRIE-research-replay",
                        help="bundle folder to create (must not exist)")
    parser.add_argument("--audit", type=Path, help="optional joint-diff.csv to include as audit/joint-diff.csv")
    parser.add_argument("--drop-captions", action="store_true",
                        help="remove the text column of hit_count.csv, for a copy that will be public")
    parser.add_argument("--no-zip", action="store_true", help="do not also write the .zip next to the folder")
    args = parser.parse_args()
    build(args.runs, args.out, args.audit, args.drop_captions, not args.no_zip)
