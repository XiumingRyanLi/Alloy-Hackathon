"""Launch all three configurations; stop their processes together with Ctrl-C."""

import subprocess
import sys
import time

from .configurations import CONFIGURATIONS


def main():
    processes = []
    try:
        for config in CONFIGURATIONS.values():
            processes.append(subprocess.Popen([
                sys.executable, "-m", "framesafe_sim.cli", "--setup", config.name,
                "--port", str(config.port), "--host", "127.0.0.1",
            ]))
        while all(p.poll() is None for p in processes):
            time.sleep(0.5)
        raise RuntimeError("A configuration stopped; see the server output above.")
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    main()
