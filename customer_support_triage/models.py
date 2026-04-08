"""Typed models for the Customer Support Triage environment."""

from __future__ import annotations

from enum import Enum
from typing import Any

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel, Field, model_validator


class ActionType(str, Enum):
    """Supported support workflow actions."""

    CLASSIFY_TICKET = "classify_ticket"
    REQUEST_MISSING_INFO = "request_missing_info"
    ISSUE_REFUND = "issue_refund"
    OFFER_REPLACEMENT = "offer_replacement"
    ESCALATE_TO_HUMAN = "escalate_to_human"
    SEND_RESOLUTION = "send_resolution"
    CLOSE_TICKET = "close_ticket"


class SupportAction(Action):
    """Structured agent action for customer support work."""

    action_type: ActionType = Field(..., description="The operation to perform.")
    category: str | None = Field(
        default=None,
        description="Ticket category guess for classify_ticket.",
    )
    message: str | None = Field(
        default=None,
        description="Customer-facing message for request_missing_info or send_resolution.",
    )
    reason: str | None = Field(
        default=None,
        description="Internal reason for remediation or escalation.",
    )
    requested_fields: list[str] = Field(
        default_factory=list,
        description="Specific pieces of information requested from the customer.",
    )
    refund_amount: float | None = Field(
        default=None,
        ge=0.0,
        description="Refund amount for issue_refund.",
    )
    resolution_code: str | None = Field(
        default=None,
        description="Resolution code, such as full_refund or manual_review.",
    )

    @model_validator(mode="after")
    def validate_action_payload(self) -> "SupportAction":
        """Enforce action-specific payload requirements."""
        action_type = self.action_type
        if action_type == ActionType.CLASSIFY_TICKET and not self.category:
            raise ValueError("category is required for classify_ticket")
        if action_type == ActionType.REQUEST_MISSING_INFO:
            if not self.requested_fields:
                raise ValueError(
                    "requested_fields must contain at least one field for request_missing_info"
                )
            if not self.message:
                raise ValueError("message is required for request_missing_info")
        if action_type == ActionType.ISSUE_REFUND and self.refund_amount is None:
            raise ValueError("refund_amount is required for issue_refund")
        if action_type in {
            ActionType.ISSUE_REFUND,
            ActionType.OFFER_REPLACEMENT,
            ActionType.ESCALATE_TO_HUMAN,
            ActionType.SEND_RESOLUTION,
        } and not self.reason:
            raise ValueError(f"reason is required for {action_type.value}")
        if action_type == ActionType.SEND_RESOLUTION and not self.message:
            raise ValueError("message is required for send_resolution")
        if action_type == ActionType.CLOSE_TICKET and not self.reason:
            raise ValueError("reason is required for close_ticket")
        return self


class TrajectoryReward(BaseModel):
    """Detailed reward object for local training loops and tests."""

    value: float = Field(..., description="Scalar reward value for the step.")
    components: dict[str, float] = Field(
        default_factory=dict,
        description="Reward component contributions.",
    )
    explanation: str = Field(
        default="",
        description="Human-readable summary of the reward computation.",
    )
    grade: float | None = Field(
        default=None,
        description="Normalized task grade when available.",
    )


class TicketObservation(Observation):
    """Observation returned to the agent after every step."""

    task_id: str = Field(..., description="Current task identifier.")
    task_title: str = Field(..., description="Short task title.")
    customer_name: str = Field(..., description="Customer name.")
    customer_message: str = Field(..., description="Latest customer-visible message.")
    inbox_summary: str = Field(..., description="Short description of the ticket.")
    account_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Visible account and order context.",
    )
    prior_actions: list[dict[str, Any]] = Field(
        default_factory=list,
        description="History of prior actions with visible outcomes.",
    )
    allowed_actions: list[ActionType] = Field(
        default_factory=list,
        description="Actions currently permitted.",
    )
    remaining_steps: int = Field(..., ge=0, description="Remaining step budget.")
    progress_summary: dict[str, bool] = Field(
        default_factory=dict,
        description="Visible progress flags for the workflow.",
    )
    latest_system_message: str = Field(
        default="",
        description="Deterministic system response to the most recent action.",
    )


class SupportState(State):
    """Full internal state for grading and debugging."""

    task_id: str = Field(default="", description="Current task identifier.")
    task_title: str = Field(default="", description="Current task title.")
    max_steps: int = Field(default=6, ge=1, description="Maximum steps in episode.")
    customer_name: str = Field(default="", description="Customer name.")
    visible_message: str = Field(default="", description="Latest visible customer message.")
    hidden_category: str = Field(default="", description="Gold ticket category.")
    expected_resolution: str = Field(
        default="",
        description="Gold remediation path for the task.",
    )
    info_requirements: list[str] = Field(
        default_factory=list,
        description="Fields the agent must request before resolution, if any.",
    )
    provided_info: dict[str, Any] = Field(
        default_factory=dict,
        description="Information revealed during the episode.",
    )
    action_history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Full normalized action history.",
    )
    visible_history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Customer-visible action history.",
    )
    progress_flags: dict[str, bool] = Field(
        default_factory=dict,
        description="Internal progress tracking flags.",
    )
    latest_system_message: str = Field(
        default="",
        description="System response to the latest action.",
    )
    done_reason: str | None = Field(
        default=None,
        description="Why the episode terminated.",
    )
    final_grade: float | None = Field(
        default=None,
        description="Final grader score.",
    )
    reward_history: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Per-step reward breakdowns.",
    )
