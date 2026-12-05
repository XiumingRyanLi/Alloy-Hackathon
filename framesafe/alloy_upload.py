"""Upload exported FrameSafe run folders to Alloy Storage.

Needs an Alloy Storage API key (Storage → Data → API keys) in the environment:
    export ALLOY_API_KEY=...        never commit or print it
    export ALLOY_DATA_URL=...       the Catalog endpoint shown with the key

python -m framesafe.alloy_upload recordings/alloy/<run folder> [...]
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

STORAGE_ROOT = "framesafe/runs"


class AlloyConfigError(RuntimeError):
    """Alloy credentials are not configured."""


def storage_path(folder: Path) -> str:
    return f"{STORAGE_ROOT}/{Path(folder).name}"


def _default_connect():
    from alloy import storage  # Imported lazily: the gate core does not need the SDK.
    return storage.connect()


def upload_run(folder: Path, connect=_default_connect) -> dict:
    missing = [k for k in ("ALLOY_API_KEY", "ALLOY_DATA_URL") if not os.environ.get(k)]
    if missing:
        raise AlloyConfigError(
            f"Set {' and '.join(missing)} (Alloy Storage → Data → API keys) before uploading.")
    folder = Path(folder)
    with connect() as store:
        result = store.upload_folder(str(folder), path=storage_path(folder), overwrite=False)
    return {"prefix": result.prefix, "keys": [f.key for f in result.files]}


def main(argv=None) -> int:
    folders = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not folders:
        print(__doc__)
        return 2
    for folder in folders:
        result = upload_run(folder)
        print(f"uploaded {folder.name} → {result['prefix']} ({len(result['keys'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
