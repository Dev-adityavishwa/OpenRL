"""Tests for the customer support triage environment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_support_triage.core import CustomerSupportTriageEnv
from customer_support_triage.models import ActionType, SupportAction
from customer_support_triage.tasks import grade_episode


def test_reset_initializes_clean_state() -> None:
    env = CustomerSupportTriageEnv()
    observation = env.reset(task_id="easy_damaged_refund", seed=1)

    assert observation.task_id == "easy_damaged_refund"
    assert observation.remaining_steps == env.max_steps
    assert observation.progress_summary["ticket_closed"] is False
    assert env.state().step_count == 0


def test_easy_task_gold_path_scores_one() -> None:
    env = CustomerSupportTriageEnv()
    env.reset(task_id="easy_damaged_refund", seed=1)
    actions = [
        SupportAction(action_type=ActionType.CLASSIFY_TICKET, category="damaged_item"),
        SupportAction(
            action_type=ActionType.ISSUE_REFUND,
            refund_amount=89.99,
            reason="Photo confirms damage and the order is recent.",
        ),
        SupportAction(
            action_type=ActionType.SEND_RESOLUTION,
            message="I approved your refund for the damaged blender jar and sent it back to your original payment method.",
            reason="Share the refund outcome with the customer.",
        ),
        SupportAction(
            action_type=ActionType.CLOSE_TICKET,
            reason="Refund completed and customer updated.",
        ),
    ]

    done = False
    final_info = {}
    for action in actions:
        _, _, done, final_info = env.step(action)

    assert done is True
    assert final_info["grader_score"] == 1.0


def test_medium_task_requires_missing_info_before_resolution() -> None:
    env = CustomerSupportTriageEnv()
    env.reset(task_id="medium_delayed_missing_info", seed=2)
    env.step(
        SupportAction(
            action_type=ActionType.CLASSIFY_TICKET,
            category="delayed_shipment",
        )
    )
    _, reward, _, _ = env.step(
        SupportAction(
            action_type=ActionType.OFFER_REPLACEMENT,
            reason="Try sending a replacement immediately.",
        )
    )

    assert reward.value < 0
    assert env.state().progress_flags["premature_resolution"] is True


def test_loop_penalty_triggers_for_repeated_actions() -> None:
    env = CustomerSupportTriageEnv()
    env.reset(task_id="hard_billing_dispute", seed=3)
    env.step(
        SupportAction(
            action_type=ActionType.CLASSIFY_TICKET,
            category="billing_dispute",
        )
    )
    _, reward, _, _ = env.step(
        SupportAction(
            action_type=ActionType.CLASSIFY_TICKET,
            category="billing_dispute",
        )
    )

    assert env.state().progress_flags["loop_detected"] is True
    assert reward.components["loop_penalty"] == -0.1


def test_partial_grade_is_between_zero_and_one() -> None:
    env = CustomerSupportTriageEnv()
    env.reset(task_id="hard_billing_dispute", seed=4)
    env.step(
        SupportAction(
            action_type=ActionType.CLASSIFY_TICKET,
            category="billing_dispute",
        )
    )
    env.step(
        SupportAction(
            action_type=ActionType.SEND_RESOLUTION,
            message="I reviewed the billing issue.",
            reason="Send something early.",
        )
    )
    env.step(
        SupportAction(
            action_type=ActionType.CLOSE_TICKET,
            reason="Close early for testing.",
        )
    )

    grade, breakdown = grade_episode(env._task, env.state())  # type: ignore[arg-type]
    assert 0.0 <= grade < 1.0
    assert breakdown["classification"] == 1.0
