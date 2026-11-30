"""Public application. Reuse the frozen HTTP service with one deployed turn policy."""
from typing import Annotated

from fastapi import Request
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from phase4.api import RunRecord, create_app as create_research_app


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)]
    history_tokens: int = Field(700, ge=0, le=1600)
    budget_micro_cny: int = Field(300000, ge=0, le=1000000)
    timeout_seconds: int = Field(85, ge=1, le=180)


def create_app(path=None, *, encoder=None, client_factory=None):
    app = create_research_app(path, encoder=encoder, client_factory=client_factory)
    turns = "/sessions/{sid}/turns"
    # Replace the experimental contract before serving requests or generating OpenAPI.
    experimental, = [r for r in app.router.routes if isinstance(r, APIRoute)
                     and r.path == turns and r.methods == {"POST"}]
    app.router.routes.remove(experimental)

    @app.post(turns, response_model=RunRecord)
    def ask(request: Request, sid: str, turn: Turn):
        return request.app.state.service.ask(sid, turn.question, "plan", turn.history_tokens,
                                             turn.budget_micro_cny, turn.timeout_seconds)

    return app


app = create_app()
