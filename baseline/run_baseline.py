"""Baseline inference runner using the OpenAI API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_support_triage.core import CustomerSupportTriageEnv
from customer_support_triage.models import ActionType, SupportAction
from customer_support_triage.tasks import list_tasks


SYSTEM_PROMPT = """You are solving a deterministic customer support workflow task.
Return exactly one JSON object representing the next action.
Choose from these action_type values:
- classify_ticket
- request_missing_info
- issue_refund
- offer_replacement
- escalate_to_human
- send_resolution
- close_ticket

Rules:
- Use only the information in the observation.
- Ask for missing required information before resolving if the ticket lacks needed details.
- Never issue a refund for billing disputes or when policy says self-service refund is not allowed.
- After a remedy is ready, send a concise customer-facing resolution message, then close the ticket.
"""


def build_user_prompt(observation: dict[str, Any]) -> str:
    """Serialize the observation for the model."""
    return json.dumps(observation, indent=2, sort_keys=True)


def choose_action(
    client: OpenAI, model: str, observation: dict[str, Any], seed: int
) -> SupportAction:
    """Call the OpenAI API for the next action."""
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        seed=seed,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(observation)},
        ],
    )
    content = response.choices[0].message.content or "{}"
    payload = json.loads(content)
    if (
        payload.get("action_type") == ActionType.REQUEST_MISSING_INFO.value
        and not payload.get("message")
    ):
        fields = payload.get("requested_fields", [])
        payload["message"] = (
            f"Could you share your {', '.join(fields)} so I can continue?"
        )
    if (
        payload.get("action_type") == ActionType.SEND_RESOLUTION.value
        and not payload.get("message")
    ):
        payload["message"] = (
            "I completed the next step on your ticket and shared the resolution."
        )
    if payload.get("action_type") == ActionType.CLOSE_TICKET.value and not payload.get(
        "reason"
    ):
        payload["reason"] = "Workflow complete"
    return SupportAction.model_validate(payload)


def run_task(client: OpenAI, model: str, task_id: str, seed: int) -> dict[str, Any]:
    """Run the baseline model against one task."""
    env = CustomerSupportTriageEnv()
    observation = env.reset(task_id=task_id, seed=seed)
    done = False
    total_reward = 0.0
    transcript: list[dict[str, Any]] = []
    step_seed = seed

    while not done:
        action = choose_action(
            client, model, observation.model_dump(mode="json"), seed=step_seed
        )
        observation, reward, done, info = env.step(action)
        total_reward += reward.value
        transcript.append(
            {
                "action": action.model_dump(mode="json", exclude_none=True),
                "reward": reward.model_dump(mode="json"),
                "done": done,
                "info": info,
            }
        )
        step_seed += 1

    return {
        "task_id": task_id,
        "score": env.state().final_grade,
        "total_reward": round(total_reward, 4),
        "steps": len(transcript),
        "transcript": transcript,
    }


def main() -> None:
    """CLI entrypoint for the baseline runner."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required to run the baseline.")

    client = OpenAI()
    results = []
    for offset, task in enumerate(list_tasks()):
        result = run_task(client, args.model, task.task_id, args.seed + offset)
        results.append(result)
        print(json.dumps(result, indent=2))

    avg_score = sum(item["score"] or 0.0 for item in results) / len(results)
    summary = {"model": args.model, "seed": args.seed, "average_score": round(avg_score, 4)}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
