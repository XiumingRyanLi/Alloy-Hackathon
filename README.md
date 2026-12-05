# Alloy-Hackathon
Alloy-OpenAI Hackathon

## Python environment setup

The project uses a Python virtual environment (`.venv/` in the repo root) so dependencies
don't leak into your system Python. Packages live in `requirements.txt`; currently:

- **mujoco**: physics simulation
- **colcon-common-extensions**: `colcon` build tool for the workspace

### Prerequisites

- Python 3.10+ (`python3 --version`)
- The `venv` module. On Ubuntu/Debian (including WSL) it's a separate package:

  ```bash
  sudo apt update
  sudo apt install python3-venv   # or python3.12-venv to match your exact version
  ```

### First-time setup

From the repo root:

```bash
./setup_venv.sh
source .venv/bin/activate
```

The script creates `.venv/` (if it doesn't exist), upgrades `pip`, and installs everything in
`requirements.txt`. Check that it worked:

```bash
python -c "import mujoco; print(mujoco.__version__)"
colcon --help
```

### Daily use

Activate the venv in every new terminal before working:

```bash
source .venv/bin/activate
```

Leave it with `deactivate`.

### When to re-run `./setup_venv.sh`

The script is safe to run repeatedly: it reuses the existing venv and only installs what's
missing or changed. Re-run it when:

- you've just cloned the repo
- you pulled changes that touched `requirements.txt`
- an import fails with `ModuleNotFoundError` for a package that's listed in `requirements.txt`

To start over from a clean environment (for example after a Python upgrade, or if the venv is
broken):

```bash
./setup_venv.sh --recreate
```

## Updating the environment (`requirements.txt`)

`requirements.txt` is the single source of truth for Python dependencies. Commit any change to
it so everyone else picks it up.

**Add a package**

1. Add a line to `requirements.txt`, e.g. `numpy` (or `numpy==2.1.3` to pin a version).
2. Run `./setup_venv.sh` to install it.
3. Commit `requirements.txt`.

You can also `pip3 install <pkg>` inside the activated venv to try something out, but add it to
`requirements.txt` once you depend on it, otherwise nobody else will have it.

**Upgrade a package**

- Unpinned: `pip3 install --upgrade <pkg>` inside the venv.
- Pinned: change the version in `requirements.txt`, then run `./setup_venv.sh`.

**Remove a package**

1. Delete its line from `requirements.txt`.
2. Run `pip3 uninstall <pkg>`, or `./setup_venv.sh --recreate` for a clean env.

**Pin exactly what you have** (for a reproducible snapshot):

```bash
pip3 freeze > requirements.txt
```

This lists every transitive dependency too, so only do it when you want the whole environment
locked.

**After pulling teammates' changes:** if `requirements.txt` changed, run `./setup_venv.sh`.

### Script options

| Variable / flag | Default    | Meaning                                  |
|-----------------|------------|------------------------------------------|
| `--recreate`    | off        | Delete the venv and rebuild it           |
| `VENV_DIR`      | `.venv`    | Where to create the venv                 |
| `PYTHON`        | `python3`  | Interpreter used to create the venv      |

Example: `PYTHON=python3.11 ./setup_venv.sh --recreate`

## Building with colcon

With the venv active, from the workspace root:

```bash
colcon build
```

Build outputs (`build/`, `install/`, `log/`) are git-ignored.
