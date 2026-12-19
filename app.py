"""Part F: the Swiggy Care Copilot API (localhost only).

Start it from the repository root with:

    uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health        status, model version, threshold, routing classifier
    POST /predict-risk  one cleaned order -> refund-risk probability + flag   (Part B)
    POST /triage        ticket text -> category + confidence                  (Part C)
    POST /ask           message + session_id -> agent answer + trace           (Parts D, E)

Invalid payloads are rejected by pydantic with HTTP 422 and a JSON error body;
any unexpected failure returns HTTP 500 with a JSON error instead of crashing.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import date
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import ROUTING_CLASSIFIER, classify_ticket

City = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai", "Jaipur", "Lucknow", "Indore", "Coimbatore"]

SESSIONS: dict[str, Memory] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm up every model once so the first request is not slow.
    load_model(DEFAULT_VERSION)
    classify_ticket("warm up")
    run_agent("How long does a card refund take?", Memory())
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)})


# ----------------------------------------------------------------- schemas
class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (refund_requested excluded)."""
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field("NEW", max_length=20)
    customer_id: str = Field(..., pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(..., ge=0, le=23)
    city: City
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1, le=50)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0, le=15)
    promised_eta_min: int = Field(..., gt=0, le=300)
    actual_delivery_min: int = Field(..., gt=0, le=600)
    restaurant_rating: Optional[float] = Field(None, ge=0, le=5)
    customer_age: Optional[float] = Field(None, ge=10, le=100)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0)
    is_high_value_order: Optional[bool] = None


class RiskOut(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    is_risky: bool
    model_version: str


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class TriageOut(BaseModel):
    category: str
    confidence: float


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., max_length=2000)
    session_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


class AskOut(BaseModel):
    session_id: str
    answer: str
    tools_called: list[str]
    thought: str
    trace: list[dict]
    turn: int


# --------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD,
            "routing_classifier": ROUTING_CLASSIFIER, "active_sessions": len(SESSIONS)}


@app.post("/predict-risk", response_model=RiskOut)
def predict_risk(order: OrderIn) -> RiskOut:
    data = order.model_dump()
    data["order_date"] = order.order_date.isoformat()
    if data["is_high_value_order"] is None:
        data.pop("is_high_value_order")
    p = predict_one(data)
    return RiskOut(order_id=order.order_id, risk_probability=round(p, 6), risk_threshold=RISK_THRESHOLD,
                   is_risky=p >= RISK_THRESHOLD, model_version=DEFAULT_VERSION)


@app.post("/triage", response_model=TriageOut)
def triage(ticket: TicketIn) -> TriageOut:
    category, confidence = classify_ticket(ticket.text)
    return TriageOut(category=category, confidence=round(confidence, 4))


@app.post("/ask", response_model=AskOut)
def ask(req: AskIn) -> AskOut:
    memory = SESSIONS.setdefault(req.session_id, Memory())
    result = run_agent(req.message, memory)
    return AskOut(session_id=req.session_id, answer=result["answer"], tools_called=result["tools_called"],
                  thought=result["thought"], trace=result["trace"], turn=memory.user_turns)
