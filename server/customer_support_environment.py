"""OpenEnv server adapter for the local customer support environment."""

from __future__ import annotations

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from customer_support_triage.core import CustomerSupportTriageEnv
from customer_support_triage.models import SupportAction, SupportState, TicketObservation


class CustomerSupportEnvironment(
    Environment[SupportAction, TicketObservation, SupportState]
):
    """Adapter that exposes the local environment through OpenEnv."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._env = CustomerSupportTriageEnv()
        self._state = SupportState()

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: object,
    ) -> TicketObservation:
        task_id = kwargs.get("task_id")
        observation = self._env.reset(
            task_id=task_id if isinstance(task_id, str) else None,
            seed=seed,
            episode_id=episode_id,
        )
        self._state = self._env.state()
        return observation

    def step(
        self,
        action: SupportAction,
        timeout_s: float | None = None,
        **kwargs: object,
    ) -> TicketObservation:
        observation, _, _, _ = self._env.step(action)
        self._state = self._env.state()
        return observation

    @property
    def state(self) -> SupportState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="Customer Support Triage",
            description=(
                "A deterministic customer support workflow environment for RL training "
                "with ticket triage, remediation, escalation, and closure."
            ),
            version="0.1.0",
            author="Codex",
        )
