"""FastAPI app for Customer Support Triage OpenEnv."""

from __future__ import annotations

import argparse
from threading import RLock
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, Request, WebSocket, WebSocketDisconnect
from openenv.core.env_server.serialization import deserialize_action, serialize_observation
from openenv.core.env_server.types import (
    HealthResponse,
    HealthStatus,
    ResetRequest,
    ResetResponse,
    SchemaResponse,
    StepRequest,
    StepResponse,
    WSCloseMessage,
    WSErrorCode,
    WSErrorResponse,
    WSObservationResponse,
    WSResetMessage,
    WSStateMessage,
    WSStateResponse,
    WSStepMessage,
)
from pydantic import ValidationError

from customer_support_triage.models import SupportAction, SupportState, TicketObservation
from server.customer_support_environment import CustomerSupportEnvironment

app = FastAPI(
    title="Customer Support Triage OpenEnv",
    version="0.1.0",
    description=(
        "Deterministic customer support workflow environment with typed actions, "
        "observations, rewards, and task grading."
    ),
)

_http_env = CustomerSupportEnvironment()
_http_lock = RLock()


@app.get("/")
def index() -> dict[str, Any]:
    """Simple landing route for browser visits."""
    metadata = _http_env.get_metadata()
    return {
        "name": metadata.name,
        "description": metadata.description,
        "docs": "/docs",
        "health": "/health",
        "schema": "/schema",
    }


@app.post("/reset", response_model=ResetResponse)
def reset(request: ResetRequest = Body(default_factory=ResetRequest)) -> ResetResponse:
    """Reset the shared HTTP environment state."""
    kwargs = request.model_dump(exclude_unset=True)
    with _http_lock:
        observation = _http_env.reset(**kwargs)
        payload = serialize_observation(observation)
    return ResetResponse(**payload)


@app.post("/step", response_model=StepResponse)
def step(request: StepRequest) -> StepResponse:
    """Execute an action against the shared HTTP environment state."""
    action = deserialize_action(request.action, SupportAction)
    kwargs = request.model_dump(exclude_unset=True, exclude={"action"})
    with _http_lock:
        observation = _http_env.step(action, **kwargs)
        payload = serialize_observation(observation)
    return StepResponse(**payload)


@app.get("/state", response_model=SupportState)
def state() -> SupportState:
    """Return the current HTTP environment state."""
    with _http_lock:
        return _http_env.state


@app.get("/metadata")
def metadata() -> dict[str, Any]:
    """Return environment metadata."""
    return _http_env.get_metadata().model_dump()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health endpoint."""
    return HealthResponse(status=HealthStatus.HEALTHY)


@app.get("/schema", response_model=SchemaResponse)
def schema() -> SchemaResponse:
    """Return the action, observation, and state schemas."""
    return SchemaResponse(
        action=SupportAction.model_json_schema(),
        observation=TicketObservation.model_json_schema(),
        state=SupportState.model_json_schema(),
    )


@app.post("/mcp")
async def mcp_endpoint(request: Request) -> dict[str, Any]:
    """Return a structured JSON-RPC error because MCP is not implemented."""
    body = await request.json()
    return {
        "jsonrpc": "2.0",
        "id": body.get("id"),
        "error": {
            "code": -32601,
            "message": "MCP is not implemented for this environment.",
        },
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Persistent WebSocket session with isolated environment state."""
    await websocket.accept()
    env = CustomerSupportEnvironment()

    try:
        while True:
            message = await websocket.receive_json()
            msg_type = message.get("type")

            try:
                if msg_type == "reset":
                    msg = WSResetMessage(**message)
                    observation = env.reset(**msg.data)
                    response = WSObservationResponse(data=serialize_observation(observation))
                elif msg_type == "step":
                    msg = WSStepMessage(**message)
                    action = deserialize_action(msg.data, SupportAction)
                    observation = env.step(action)
                    response = WSObservationResponse(data=serialize_observation(observation))
                elif msg_type == "state":
                    WSStateMessage(**message)
                    response = WSStateResponse(data=env.state.model_dump())
                elif msg_type == "close":
                    WSCloseMessage(**message)
                    break
                else:
                    response = WSErrorResponse(
                        data={
                            "message": f"Unknown message type: {msg_type}",
                            "code": WSErrorCode.UNKNOWN_TYPE,
                        }
                    )
            except ValidationError as exc:
                response = WSErrorResponse(
                    data={
                        "message": "Invalid message",
                        "code": WSErrorCode.VALIDATION_ERROR,
                        "errors": exc.errors(),
                    }
                )
            except Exception as exc:  # pragma: no cover
                response = WSErrorResponse(
                    data={
                        "message": str(exc),
                        "code": WSErrorCode.EXECUTION_ERROR,
                    }
                )

            await websocket.send_text(response.model_dump_json())
    except WebSocketDisconnect:
        pass
    finally:
        env.close()


def main(host: str = "0.0.0.0", port: int = 5371) -> None:
    """Run the FastAPI app."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5371, help="Port to run the server on")
    args = parser.parse_args()
    if args.port == 5371:
        main()
    else:
        main(port=args.port)
        
        
        
        

