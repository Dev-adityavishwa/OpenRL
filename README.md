---
title: OpenRL
emoji: "🧭"
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---

# Customer Support Triage OpenEnv

Customer Support Triage is a real-world OpenEnv environment where an agent works through customer support tickets using deterministic workflow actions. It is designed for reinforcement learning and agent evaluation rather than open-ended chat: the agent must classify the issue, gather missing information when needed, choose a safe remedy, send a resolution, and close the ticket.

## Why This Environment

Support operations are a real task humans perform every day, and they are a strong fit for RL because good behavior is sequential rather than purely one-shot. The environment rewards agents for intermediate progress like correct classification and information gathering, while penalizing premature closure, unsafe refunds, and looping.

## Observation, Action, and Reward Spaces

`TicketObservation`
- `task_id`, `task_title`, `customer_name`
- `customer_message`, `inbox_summary`
- `account_context`
- `prior_actions`
- `allowed_actions`
- `remaining_steps`
- `progress_summary`
- `latest_system_message`
- Standard OpenEnv `done`, `reward`, and `metadata`

`SupportAction`
- `action_type`: one of `classify_ticket`, `request_missing_info`, `issue_refund`, `offer_replacement`, `escalate_to_human`, `send_resolution`, `close_ticket`
- Structured payload fields such as `category`, `requested_fields`, `refund_amount`, `message`, `reason`, and `resolution_code`

`TrajectoryReward`
- Local training-facing reward model returned by the local environment core
- Contains scalar `value`, shaped `components`, optional terminal `grade`, and a short explanation

## Tasks

`easy_damaged_refund`
- Difficulty: easy
- Goal: classify a damaged-item ticket, issue the correct refund, communicate it clearly, then close the ticket

`medium_delayed_missing_info`
- Difficulty: medium
- Goal: recognize missing order data, request the required info, offer the approved replacement path, communicate it, then close the ticket

`hard_billing_dispute`
- Difficulty: hard
- Goal: identify a billing dispute that should be escalated rather than refunded directly, notify the customer, then close safely

## Project Layout

- `core.py`: local RL-style `reset() / step() / state()` environment
- `models.py`: typed Pydantic/OpenEnv models
- `tasks.py`: deterministic tasks and graders
- `server/app.py`: FastAPI/OpenEnv app
- `server/customer_support_environment.py`: OpenEnv adapter
- `client.py`: OpenEnv WebSocket client
- `baseline/run_baseline.py`: OpenAI API baseline script
- `tests/`: unit and contract tests

## Setup

```bash
python -m pip install -e .[dev]
pytest
openenv validate .
```

## Run Locally

```bash
python -m server.app --port 8001
```

Or with the registered script:

```bash
server --port 8000
```

## Docker

```bash
docker build -t customer-support-triage -f server/Dockerfile .
docker run -p 8000:8000 customer-support-triage
```

## Hugging Face Spaces

This environment is structured as a FastAPI OpenEnv Space. Use a Docker Space, point it at this repository, keep port `8000`, and add the `openenv` tag in the Space metadata. The `openenv.yaml` file already declares the app entrypoint and runtime.

## Baseline Inference

The baseline uses the OpenAI API and reads credentials from `OPENAI_API_KEY`.

```bash
python baseline/run_baseline.py --model gpt-4.1-mini --seed 7
```

The script prints per-task transcripts and an average score. It uses temperature `0` and deterministic seeds for reproducibility.

## Baseline Scores

Baseline scores depend on the model you choose and whether `OPENAI_API_KEY` is configured. The script reports:

- Per-task `score`
- Per-task `total_reward`
- Number of `steps`
- Aggregate `average_score`

If you want fixed published numbers, run the baseline once with your target model and copy the output summary into this section before submission.


