"""Verify the extracted offline research bundle, without modifying its inputs."""
import argparse
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def compare(actual, expected):
    if actual.read_bytes() != expected.read_bytes():
        lines = difflib.unified_diff(expected.read_text().splitlines(), actual.read_text().splitlines(),
                                     fromfile=str(expected), tofile=str(actual), n=1, lineterm="")
        raise ValueError("\n".join(list(lines)[:12]))


def verify(bundle, audio=None):
    bundle = bundle.resolve()
    with TemporaryDirectory(prefix="irie-verify-") as temp:
        work = Path(temp)
        def call(*args):
            subprocess.run([sys.executable, *args], check=True, cwd=ROOT)

        rows = work / "generated.tex"
        call("scripts/report_rows.py", "--root", bundle/"runs", "--out", rows)
        compare(rows, bundle/"expected.tex")
        print("PASS: numeric table rows, including both parts of Table 6", flush=True)
        if audio is None:
            print("Table check only. Supply --audio for retrieval and ensemble replay.")
            return
        audio = audio.resolve()
        for name in ("corpus.csv", "train/queries.jsonl", "train/qrels.csv"):
            if not (audio/name).is_file():
                raise FileNotFoundError(audio/name)
        for line in (bundle/"SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = (bundle/name).resolve()
            if not path.is_relative_to(bundle) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Checksum mismatch: {name}")
        print("PASS: bundle checksums", flush=True)
        replay, ensemble = work/"replay", work/"ensemble"
        call("scripts/replay_rewrite.py", "--audio", audio, "--inputs", bundle/"inputs",
             "--out", replay)
        call("-m", "scripts.ensemble_ablation", "--audio", audio,
             "--inputs", bundle/"runs/open_comparison/ablation", "--out", ensemble)
        for folder, reference, count in [
                (replay, bundle/"runs/rewrite_study/followup/results", 8),
                (ensemble, bundle/"runs/open_comparison/ablation", 3)]:
            files = sorted(folder.glob("*.csv"))
            if len(files) != count:
                raise ValueError(f"Expected {count} CSVs in {folder}")
            for path in files:
                compare(path, reference / path.name)
            print(f"PASS: {folder.name}, {count} CSVs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Extracted IRIE-research-replay directory")
    parser.add_argument("--audio", type=Path, help="Official Task 1 audio data folder")
    args = parser.parse_args()
    verify(args.bundle, args.audio)
