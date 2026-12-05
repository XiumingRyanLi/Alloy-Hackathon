"""Antioch → Alloy: download a cloud probe-learning run and upload its evidence to Alloy Storage.

    python -m framesafe_learn.from_antioch RUN_ID [--antioch PATH] [--no-upload]

Needs a signed-in Antioch CLI and ALLOY_API_KEY / ALLOY_DATA_URL in the environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile


def fetch(run_id: str, antioch: str = "antioch", out: Path = Path("outputs")) -> Path:
    target = out / run_id
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "alloy-run.tar.gz"  # With one artifact, -o names the file itself.
    subprocess.run([antioch, "scenario", "download", run_id, "--artifact", "alloy-run.tar.gz",
                    "-o", str(archive), "--force"], check=True)
    with tarfile.open(archive) as tar:
        tar.extractall(target, filter="data")
    folder = next(p for p in target.iterdir() if p.is_dir())
    for jsonl in folder.glob("*.jsonl"):  # Runs before the .json switch: Alloy accepts JSON only.
        jsonl.with_suffix(".json").write_text(json.dumps([json.loads(l) for l in jsonl.read_text().splitlines()]))
        jsonl.unlink()
    meta = json.loads((folder / "metadata.json").read_text())
    meta["antioch_run_id"] = run_id
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    return folder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_id")
    parser.add_argument("--antioch", default="antioch", help="path to the antioch CLI")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)
    folder = fetch(args.run_id, args.antioch)
    result = json.loads((folder / "result.json").read_text())
    print(f"{folder}: promoted={result['promoted']} checks={result['checks']}")
    if not args.no_upload:
        from framesafe.alloy_upload import upload_run
        up = upload_run(folder)
        print(f"Alloy Storage: {up['prefix']} ({len(up['keys'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
