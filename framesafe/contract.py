"""Device Contract: every limit the gate enforces, loaded from JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
from pathlib import Path

DEFAULT_CONTRACT_PATH = Path(__file__).resolve().parent.parent / "contracts" / "polaris_style_tracker.json"
UNIT_SCALE = {"m": 1.0, "mm": 0.001}
QUATERNION_ORDERS = ("wxyz", "xyzw")


class ContractError(ValueError):
    """The contract is missing a field or holds an invalid value."""


@dataclass(frozen=True)
class DeviceContract:
    name: str
    sensor_units: str
    quaternion_order: str
    frames: dict
    rate_hz: float
    max_age_s: float
    min_visible_beads: int
    max_rms_m: float
    heldout_tol_m: float
    min_fit_points: int
    scale_tol: float
    reference_tol_m: float
    agreement_tol_m: float
    required_clusters: tuple
    recovery_actions: tuple

    @property
    def expected_scale(self) -> float:
        """Sensor-unit to metre factor the calibration solver should find."""
        return UNIT_SCALE[self.sensor_units]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["required_clusters"] = list(self.required_clusters)
        data["recovery_actions"] = list(self.recovery_actions)
        return data

    @property
    def version(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def contract_from_dict(data: dict) -> DeviceContract:
    names = [f.name for f in fields(DeviceContract)]
    missing = [n for n in names if n not in data]
    if missing:
        raise ContractError(f"Device Contract missing field(s): {', '.join(missing)}")
    if data["sensor_units"] not in UNIT_SCALE:
        raise ContractError(f"sensor_units must be one of {sorted(UNIT_SCALE)}, got {data['sensor_units']!r}")
    if data["quaternion_order"] not in QUATERNION_ORDERS:
        raise ContractError(f"quaternion_order must be one of {QUATERNION_ORDERS}, got {data['quaternion_order']!r}")
    values = {n: data[n] for n in names}
    for n in ("rate_hz", "max_age_s", "max_rms_m", "heldout_tol_m", "scale_tol",
              "reference_tol_m", "agreement_tol_m"):
        value = values[n]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ContractError(f"{n} must be a number, got {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise ContractError(f"{n} must be a finite positive number, got {value!r}")
        values[n] = float(value)
    for n in ("min_visible_beads", "min_fit_points"):
        value = values[n]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ContractError(f"{n} must be a positive integer, got {value!r}")
    if not isinstance(values["frames"], dict):
        raise ContractError("frames must be an object mapping frame roles to names")
    if not isinstance(values["required_clusters"], list) or "tool" not in values["required_clusters"]:
        raise ContractError("required_clusters must be a list that includes 'tool'")
    values["frames"] = dict(values["frames"])
    values["required_clusters"] = tuple(values["required_clusters"])
    values["recovery_actions"] = tuple(values["recovery_actions"])
    return DeviceContract(**values)


def load_contract(path: str | Path = DEFAULT_CONTRACT_PATH) -> DeviceContract:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Cannot read Device Contract {path}: {exc}") from exc
    return contract_from_dict(data)
