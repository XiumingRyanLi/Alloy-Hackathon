"""Read-only Alloy connection check. Never logs credentials or uploads data."""

import json
import os
import subprocess
import sys


def connection_settings():
    endpoint = os.environ.get("ALLOY_DATA_URL", "https://data.usealloy.ai").rstrip("/")
    key = os.environ.get("ALLOY_API_KEY", "")
    if not key and sys.platform == "darwin" and endpoint == "https://data.usealloy.ai":
        result = subprocess.run(
            ["security", "find-generic-password", "-a", "framesafe", "-s",
             "framesafe.alloy.data.usealloy.ai", "-w"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0:
            key = result.stdout.strip()
    if not key:
        raise ValueError("Set ALLOY_API_KEY or configure the FrameSafe macOS Keychain item.")
    if not endpoint.startswith("https://"):
        raise ValueError("ALLOY_DATA_URL must use HTTPS.")
    return endpoint, key


def main():
    try:
        endpoint, key = connection_settings()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        from alloy import storage
        with storage.connect(base_url=endpoint, api_key=key, timeout=20) as client:
            result = client.list_files(path="framesafe/runs", max_keys=1)
    except Exception as exc:
        # SDK/server exception bodies may contain signed URLs; report only safe fields.
        print(json.dumps({"connected": False, "error_type": type(exc).__name__,
                          "http_status": getattr(exc, "status_code", None)}))
        return 1
    print(json.dumps({"connected": True, "endpoint": endpoint,
                      "prefix": result.prefix, "files_in_page": len(result.files),
                      "directories_in_page": len(result.directories),
                      "uploaded": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
