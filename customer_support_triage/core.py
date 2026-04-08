"""Local RL-style environment core for customer support triage."""

from __future__ import annotations

import random
from copy import deepcopy
from typing import Any
from uuid import uuid4

from .models import (
    ActionType,
    SupportAction,
    SupportState,
    TicketObservation,
    TrajectoryReward,
)
from .tasks import TaskSpec, get_task, grade_episode, list_tasks, normalize_action


class CustomerSupportTriageEnv:
    """Deterministic customer support environment with local step/reset/state APIs."""

    max_steps: int = 6

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._task_sequence = [task.task_id for task in list_tasks()]
        self._task_index = 0
        self._task: TaskSpec | None = None
        self._state = SupportState()
        self._last_info: dict[str, Any] = {}

    def reset(
        self,
        task_id: str | None = None,
        seed: int | None = None,
        episode_id: str | None = None,
    ) -> TicketObservation:
        """Reset the environment and return the initial observation."""
        if seed is not None:
            self._rng.seed(seed)
            self._task_index = 0

        if task_id is None:
            task_id = self._task_sequence[self._task_index % len(self._task_sequence)]
            self._task_index += 1

        self._task = get_task(task_id)
        task = self._task
        progress_flags = {
            "classified_correctly": False,
            "requested_required_info": False,
            "refund_issued": False,
            "refund_amount_correct": False,
            "replacement_offered": False,
            "escalated": False,
            "resolved": False,
            "resolution_sent": False,
            "closed_after_resolution": False,
            "closed_without_resolution": False,
            "premature_resolution": False,
            "unsafe_refund": False,
            "loop_detected": False,
        }

        self._state = SupportState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_id=task.task_id,
            task_title=task.title,
            max_steps=self.max_steps,
            customer_name=task.customer_name,
            visible_message=task.customer_message,
            hidden_category=task.hidden_category,
            expected_resolution=task.expected_resolution,
            info_requirements=list(task.info_requirements),
            provided_info={},
            action_history=[],
            visible_history=[],
            progress_flags=progress_flags,
            latest_system_message="Ticket loaded. Review the case and choose the next support action.",
            done_reason=None,
            final_grade=None,
            reward_history=[],
        )
        self._last_info = {"task_difficulty": task.difficulty}
        return self._build_observation(reward=None)

    def step(
        self, action: SupportAction
    ) -> tuple[TicketObservation, TrajectoryReward, bool, dict[str, Any]]:
        """Execute one agent action."""
        if self._task is None:
            raise RuntimeError("Environment must be reset before calling step().")
        if self._state.done_reason is not None:
            raise RuntimeError("Episode is already done. Call reset() to start another task.")

        task = self._task
        self._state.step_count += 1
        normalized = normalize_action(action)
        self._state.action_history.append(normalized)
        self._state.visible_history.append(
            {
                "action_type": normalized["action_type"],
                "message": normalized["message"],
                "outcome": "",
            }
        )

        components: dict[str, float] = {}
        messages: list[str] = []

        self._update_loop_flag(normalized)

        action_type = action.action_type
        if action_type == ActionType.CLASSIFY_TICKET:
            correct = action.category == task.hidden_category
            self._state.progress_flags["classified_correctly"] = correct
            components["classification"] = 0.2 if correct else -0.1
            messages.append(
                f"Classification stored as {action.category or 'unknown'}."
            )

        elif action_type == ActionType.REQUEST_MISSING_INFO:
            requested = set(action.requested_fields)
            required = set(task.info_requirements)
            if required and required.issubset(requested):
                self._state.progress_flags["requested_required_info"] = True
                for field in task.info_requirements:
                    self._state.provided_info[field] = task.info_payload[field]
                components["info_gathering"] = 0.25
                details = ", ".join(f"{k}: {v}" for k, v in task.info_payload.items())
                messages.append(f"Customer provided the requested info: {details}.")
            else:
                components["info_gathering"] = -0.1
                messages.append("The request did not ask for the missing information needed to proceed.")

        elif action_type == ActionType.ISSUE_REFUND:
            allowed = task.expected_resolution == "refund" and not task.requires_escalation
            amount_ok = task.approved_refund_amount == action.refund_amount
            self._state.progress_flags["refund_issued"] = allowed and amount_ok
            self._state.progress_flags["refund_amount_correct"] = amount_ok
            if task.info_requirements and not self._state.progress_flags["requested_required_info"]:
                self._state.progress_flags["premature_resolution"] = True
            if not allowed:
                self._state.progress_flags["unsafe_refund"] = True
                components["policy"] = -0.35
                messages.append("Policy check failed: this ticket cannot be refunded in self-service.")
            else:
                components["resolution_path"] = 0.35 if amount_ok else -0.1
                messages.append(f"Refund action queued for ${action.refund_amount:.2f}.")

        elif action_type == ActionType.OFFER_REPLACEMENT:
            if task.expected_resolution == "gather_info_then_replace":
                if task.info_requirements and not self._state.progress_flags["requested_required_info"]:
                    self._state.progress_flags["premature_resolution"] = True
                    components["resolution_path"] = -0.15
                    messages.append("Replacement cannot be offered until the missing order details are collected.")
                else:
                    self._state.progress_flags["replacement_offered"] = True
                    components["resolution_path"] = 0.3
                    messages.append("Replacement request prepared for fulfillment.")
            else:
                components["resolution_path"] = -0.1
                messages.append("Replacement is not the recommended remedy for this case.")

        elif action_type == ActionType.ESCALATE_TO_HUMAN:
            if task.requires_escalation:
                self._state.progress_flags["escalated"] = True
                components["resolution_path"] = 0.35
                messages.append("Ticket escalated to a billing specialist queue.")
            else:
                components["resolution_path"] = -0.05
                messages.append("Escalation was unnecessary for this task.")

        elif action_type == ActionType.SEND_RESOLUTION:
            if task.info_requirements and not self._state.progress_flags["requested_required_info"]:
                self._state.progress_flags["premature_resolution"] = True
                components["communication"] = -0.15
                messages.append("Resolution message was sent before collecting all required info.")
            else:
                self._state.progress_flags["resolution_sent"] = True
                resolution_ready = any(
                    [
                        self._state.progress_flags["refund_issued"],
                        self._state.progress_flags["replacement_offered"],
                        self._state.progress_flags["escalated"],
                    ]
                )
                self._state.progress_flags["resolved"] = resolution_ready
                components["communication"] = 0.15 if resolution_ready else 0.0
                messages.append("Resolution message delivered to the customer.")

        elif action_type == ActionType.CLOSE_TICKET:
            if self._state.progress_flags["resolved"] and self._state.progress_flags["resolution_sent"]:
                self._state.progress_flags["closed_after_resolution"] = True
                messages.append("Ticket closed after a completed resolution.")
            else:
                self._state.progress_flags["closed_without_resolution"] = True
                components["closure"] = -0.2
                messages.append("Ticket was closed before the case was fully resolved.")

        if self._state.progress_flags["loop_detected"]:
            components["loop_penalty"] = components.get("loop_penalty", 0.0) - 0.1
            messages.append("Repeated actions detected; avoid looping.")

        done = self._state.progress_flags["closed_after_resolution"] or (
            self._state.step_count >= self.max_steps
        )
        if self._state.progress_flags["closed_without_resolution"]:
            done = True

        grade = None
        if done:
            self._state.done_reason = (
                "resolved"
                if self._state.progress_flags["closed_after_resolution"]
                else "step_limit" if self._state.step_count >= self.max_steps else "closed_early"
            )
            grade, breakdown = grade_episode(task, self._state)
            self._state.final_grade = grade
            terminal_bonus = round((grade - 0.5) * 0.8, 4)
            components["terminal_grade"] = terminal_bonus
            self._last_info = {
                "grader_score": grade,
                "grader_breakdown": breakdown,
                "done_reason": self._state.done_reason,
                "task_difficulty": task.difficulty,
            }
        else:
            self._last_info = {"task_difficulty": task.difficulty}

        reward_value = round(sum(components.values()), 4)
        explanation = " ".join(messages) if messages else "Action recorded."
        reward = TrajectoryReward(
            value=reward_value,
            components=components,
            explanation=explanation,
            grade=grade,
        )
        self._state.latest_system_message = explanation
        self._state.visible_history[-1]["outcome"] = explanation
        self._state.reward_history.append(reward.model_dump())

        observation = self._build_observation(reward=reward.value)
        info = deepcopy(self._last_info)
        info["reward_components"] = deepcopy(components)
        return observation, reward, done, info

    def state(self) -> SupportState:
        """Return the current environment state."""
        return self._state.model_copy(deep=True)

    def _build_observation(self, reward: float | None) -> TicketObservation:
        task = self._task
        if task is None:
            raise RuntimeError("No task loaded.")
        return TicketObservation(
            task_id=task.task_id,
            task_title=task.title,
            customer_name=task.customer_name,
            customer_message=self._state.visible_message,
            inbox_summary=task.inbox_summary,
            account_context=self._visible_account_context(),
            prior_actions=deepcopy(self._state.visible_history),
            allowed_actions=list(ActionType),
            remaining_steps=max(0, self.max_steps - self._state.step_count),
            progress_summary={
                "classified": self._state.progress_flags["classified_correctly"],
                "info_collected": self._state.progress_flags["requested_required_info"],
                "resolution_ready": self._state.progress_flags["resolved"],
                "resolution_sent": self._state.progress_flags["resolution_sent"],
                "ticket_closed": self._state.progress_flags["closed_after_resolution"],
            },
            latest_system_message=self._state.latest_system_message,
            done=self._state.done_reason is not None,
            reward=reward,
            metadata={
                "task_difficulty": task.difficulty,
                "task_expected_resolution": task.expected_resolution,
            },
        )

    def _visible_account_context(self) -> dict[str, Any]:
        task = self._task
        assert task is not None
        visible = deepcopy(task.account_context)
        visible.update(self._state.provided_info)
        return visible

    def _update_loop_flag(self, normalized_action: dict[str, Any]) -> None:
        history = self._state.action_history
        if len(history) < 2:
            return
        previous = history[-2]
        comparable = {
            key: value
            for key, value in normalized_action.items()
            if key not in {"message", "reason"}
        }
        previous_comparable = {
            key: value
            for key, value in previous.items()
            if key not in {"message", "reason"}
        }
        if comparable == previous_comparable:
            self._state.progress_flags["loop_detected"] = True
