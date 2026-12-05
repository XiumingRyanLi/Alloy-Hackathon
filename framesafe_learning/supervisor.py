"""Optional OpenAI supervisor for unresolved, Alloy-backed evidence bundles.

This module is not in the real-time control path.  It can select only bounded
recovery classes and never returns poses, trajectories, torques or approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
import os
from pathlib import Path
from typing import Literal


SupervisorAction = Literal[
    "recalibrate", "run_fixed_fallback", "launch_warm_start_training",
    "human_review", "remain_paused",
]


@dataclass(frozen=True)
class RecoveryRecommendation:
    diagnosis: str
    confidence: float
    action: SupervisorAction
    reason: str
    model: str

    def to_dict(self):
        return asdict(self)


def validate_alloy_context(context: dict) -> dict:
    """Require provenance before any remote diagnosis is requested."""

    mission_ids = context.get("mission_ids")
    signals = context.get("signals")
    if not isinstance(mission_ids, list) or not mission_ids:
        raise ValueError("Alloy context requires at least one mission_id")
    if not isinstance(signals, dict) or not signals:
        raise ValueError("Alloy context requires structured signals")
    return context


class OpenAIRecoverySupervisor:
    def __init__(self, model: str | None = None, client=None):
        self.model = model or os.environ.get("OPENAI_SUPERVISOR_MODEL", "gpt-6-luna")
        self._client = client

    def recommend(self, alloy_context: dict) -> RecoveryRecommendation:
        context = validate_alloy_context(alloy_context)
        try:
            from pydantic import BaseModel, Field
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - dependency path is environment-specific
            raise RuntimeError("Install the 'supervisor' extra to call the OpenAI API") from exc

        class RecommendationSchema(BaseModel):
            diagnosis: str
            confidence: float = Field(ge=0.0, le=1.0)
            action: SupervisorAction
            reason: str

        client = self._client or OpenAI()
        response = client.responses.parse(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are the FrameSafe offline recovery supervisor. Select exactly one "
                        "bounded recovery class from the schema using the supplied Alloy evidence. "
                        "Never provide robot motion, poses, trajectories, torques, calibration "
                        "approval, or clinical advice. If evidence is insufficient, remain_paused."
                    ),
                },
                {"role": "user", "content": json.dumps(context, sort_keys=True)},
            ],
            text_format=RecommendationSchema,
        )
        parsed = response.output_parsed
        if parsed is None:
            raise RuntimeError("OpenAI supervisor returned no completed structured output")
        return RecoveryRecommendation(model=self.model, **parsed.model_dump())


def fail_closed_recommendation(reason: str, model: str = "unavailable"):
    """Local response for API errors, refusals, timeouts or missing credentials."""

    return RecoveryRecommendation(
        diagnosis="unresolved",
        confidence=0.0,
        action="remain_paused",
        reason=reason,
        model=model,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alloy-context", required=True,
                        help="JSON retrieved from Alloy with mission_ids and signals")
    parser.add_argument("--output", default="recordings/openai-supervisor.json")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    supervisor = OpenAIRecoverySupervisor(model=args.model)
    try:
        context = json.loads(Path(args.alloy_context).read_text())
        result = supervisor.recommend(context)
    except Exception as exc:  # API errors and incomplete evidence must fail closed.
        result = fail_closed_recommendation(str(exc), supervisor.model)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    print(output)


if __name__ == "__main__":
    main()
