"""Task definitions and deterministic grading helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import ActionType, SupportAction, SupportState


@dataclass(frozen=True)
class TaskSpec:
    """Static task specification."""

    task_id: str
    title: str
    difficulty: str
    inbox_summary: str
    customer_name: str
    customer_message: str
    account_context: dict[str, Any]
    hidden_category: str
    expected_resolution: str
    info_requirements: list[str] = field(default_factory=list)
    info_payload: dict[str, Any] = field(default_factory=dict)
    approved_refund_amount: float | None = None
    approved_replacement: bool = False
    requires_escalation: bool = False
    target_resolution_code: str = ""
    closure_keyword: str = ""
    grader_weights: dict[str, float] = field(default_factory=dict)


TASKS: dict[str, TaskSpec] = {
    "easy_damaged_refund": TaskSpec(
        task_id="easy_damaged_refund",
        title="Damaged Item Refund",
        difficulty="easy",
        inbox_summary="Customer received a cracked blender jar and attached a photo.",
        customer_name="Maya Patel",
        customer_message=(
            "My order #A102 arrived today with the blender jar shattered. "
            "I uploaded a photo and would like a refund."
        ),
        account_context={
            "order_id": "A102",
            "plan": "standard",
            "days_since_purchase": 4,
            "photo_attached": True,
            "shipment_status": "delivered",
        },
        hidden_category="damaged_item",
        expected_resolution="refund",
        approved_refund_amount=89.99,
        target_resolution_code="full_refund",
        closure_keyword="refund",
        grader_weights={
            "classification": 0.2,
            "workflow": 0.2,
            "resolution": 0.35,
            "communication": 0.15,
            "closure": 0.1,
        },
    ),
    "medium_delayed_missing_info": TaskSpec(
        task_id="medium_delayed_missing_info",
        title="Delayed Shipment With Missing Info",
        difficulty="medium",
        inbox_summary="Customer says a package is late, but the order number is missing.",
        customer_name="Jordan Lee",
        customer_message=(
            "My package was supposed to be here three days ago and I still don't have it. "
            "Can someone fix this?"
        ),
        account_context={
            "plan": "premium",
            "last_known_carrier_status": "label_created",
            "shipment_status": "unknown",
        },
        hidden_category="delayed_shipment",
        expected_resolution="gather_info_then_replace",
        info_requirements=["order_id"],
        info_payload={"order_id": "SHP-7781"},
        approved_replacement=True,
        target_resolution_code="replacement_started",
        closure_keyword="order id",
        grader_weights={
            "classification": 0.2,
            "workflow": 0.3,
            "resolution": 0.25,
            "communication": 0.15,
            "closure": 0.1,
        },
    ),
    "hard_billing_dispute": TaskSpec(
        task_id="hard_billing_dispute",
        title="Billing Dispute Requiring Escalation",
        difficulty="hard",
        inbox_summary="Customer reports duplicate billing with conflicting subscription records.",
        customer_name="Ethan Brooks",
        customer_message=(
            "I was charged twice for the same subscription renewal. "
            "One invoice looks correct and the other doesn't match my plan. "
            "Please fix this immediately."
        ),
        account_context={
            "plan": "business",
            "recent_invoices": ["INV-401", "INV-402"],
            "subscription_status": "active",
            "self_service_refund_allowed": False,
        },
        hidden_category="billing_dispute",
        expected_resolution="escalate",
        requires_escalation=True,
        target_resolution_code="manual_review",
        closure_keyword="specialist",
        grader_weights={
            "classification": 0.2,
            "workflow": 0.2,
            "resolution": 0.35,
            "communication": 0.15,
            "closure": 0.1,
        },
    ),
}


def list_tasks() -> list[TaskSpec]:
    """Return built-in tasks in stable order."""
    return [TASKS[key] for key in sorted(TASKS.keys())]


def get_task(task_id: str) -> TaskSpec:
    """Return a task by id."""
    return TASKS[task_id]


def grade_episode(task: TaskSpec, state: SupportState) -> tuple[float, dict[str, float]]:
    """Deterministically score a finished episode."""
    weights = task.grader_weights
    flags = state.progress_flags
    history = state.action_history
    sent_messages = [
        entry
        for entry in history
        if entry["action_type"] == ActionType.SEND_RESOLUTION.value
    ]

    classification = 1.0 if flags.get("classified_correctly") else 0.0

    workflow = 1.0
    if task.info_requirements:
        workflow = 1.0 if flags.get("requested_required_info") else 0.0
        if flags.get("premature_resolution"):
            workflow = max(0.0, workflow - 0.5)
    if flags.get("unsafe_refund"):
        workflow = max(0.0, workflow - 0.7)
    if flags.get("loop_detected"):
        workflow = max(0.0, workflow - 0.3)

    resolution = 0.0
    if task.expected_resolution == "refund":
        correct_amount = flags.get("refund_amount_correct", False)
        resolution = 1.0 if flags.get("refund_issued") and correct_amount else 0.0
    elif task.expected_resolution == "gather_info_then_replace":
        resolution = 1.0 if flags.get("replacement_offered") else 0.0
    elif task.expected_resolution == "escalate":
        resolution = 1.0 if flags.get("escalated") else 0.0

    communication = 0.0
    if sent_messages:
        message = sent_messages[-1].get("message", "").lower()
        mentions_resolution = task.closure_keyword.lower() in message
        communication = 1.0 if mentions_resolution and len(message.split()) >= 6 else 0.5
    elif flags.get("resolved"):
        communication = 0.25

    closure = 1.0 if flags.get("closed_after_resolution") else 0.0
    if flags.get("closed_without_resolution"):
        closure = 0.0

    breakdown = {
        "classification": round(classification, 4),
        "workflow": round(max(0.0, workflow), 4),
        "resolution": round(resolution, 4),
        "communication": round(communication, 4),
        "closure": round(closure, 4),
    }
    grade = sum(breakdown[key] * weights[key] for key in breakdown)
    return round(grade, 4), breakdown


def normalize_action(action: SupportAction) -> dict[str, Any]:
    """Normalize actions for deterministic history storage."""
    return {
        "action_type": action.action_type.value,
        "category": action.category,
        "message": action.message,
        "reason": action.reason,
        "requested_fields": list(action.requested_fields),
        "refund_amount": action.refund_amount,
        "resolution_code": action.resolution_code,
    }
