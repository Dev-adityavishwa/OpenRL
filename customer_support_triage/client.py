"""OpenEnv client for the customer support triage environment."""

from __future__ import annotations

from typing import Any

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import SupportAction, SupportState, TicketObservation


class CustomerSupportTriageEnvClient(
    EnvClient[SupportAction, TicketObservation, SupportState]
):
    """Persistent OpenEnv client for the deployed environment."""

    def _step_payload(self, action: SupportAction) -> dict[str, Any]:
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[TicketObservation]:
        observation = TicketObservation.model_validate(
            {
                **payload.get("observation", {}),
                "done": payload.get("done", False),
                "reward": payload.get("reward"),
            }
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict[str, Any]) -> SupportState:
        return SupportState.model_validate(payload)
