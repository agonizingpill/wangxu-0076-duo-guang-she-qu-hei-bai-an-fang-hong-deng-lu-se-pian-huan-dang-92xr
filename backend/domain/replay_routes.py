"""HTTP surface for the 500-order historical replay and per-order readback."""
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from core.access import allow
from core.db import transaction
from core.errors import DomainError
from domain.replay import (
    ReplayOrder,
    batch_detail,
    latest_result,
    load_history_orders,
    load_trial_orders,
    replay_orders,
)

router = APIRouter(prefix="/replay", tags=["历史单批量重放"])
alias_router = APIRouter(tags=["历史单批量重放"])


class ReplayRunRequest(BaseModel):
    orders: list[dict] | None = None
    label: str = "api-replay"


def _execute_run(body: ReplayRunRequest, actor: dict) -> dict:
    with transaction() as conn:
        if body.orders:
            try:
                orders = [ReplayOrder.from_raw(raw) for raw in body.orders]
            except (KeyError, TypeError, ValueError) as exc:
                raise DomainError(422, f"Invalid replay order payload: {exc}") from exc
            source = "payload"
        else:
            orders = load_history_orders(conn)
            source = "history_orders"
            if not orders:
                orders = load_trial_orders(conn)
                source = "filter_trials"
        if not orders:
            raise DomainError(409, "No historical orders found to replay")
        return replay_orders(
            conn, orders, label=body.label, actor=actor["username"], source=source
        )


@router.post("/run")
def run(body: ReplayRunRequest, actor=Depends(allow("operator", "admin"))):
    """Replay an inline order set, or every persisted historical order."""
    return _execute_run(body, actor)


@router.post("")
def run_root(body: ReplayRunRequest, actor=Depends(allow("operator", "admin"))):
    """Root alias for ``POST /replay/run``."""
    return _execute_run(body, actor)


@router.post("/history")
def run_history(actor=Depends(allow("operator", "admin"))):
    """Replay all orders stored in ``history_orders`` (fallback: filter trials)."""
    return _execute_run(ReplayRunRequest(label="history-replay"), actor)


@alias_router.post("/batch-replay")
def batch_replay(body: ReplayRunRequest, actor=Depends(allow("operator", "admin"))):
    """Conventional top-level alias for ``POST /replay/run``."""
    return _execute_run(body, actor)


@router.get("/batches")
def list_batches(limit: int = Query(50, ge=1, le=200), _user=Depends(allow())):
    with transaction() as conn:
        return conn.execute(
            """
            SELECT id, label, rule_version, source, total, released, hold, certified,
                   model_ready, model_hold, strip_over, false_release,
                   safe_total, safe_released, certificates_preserved,
                   certificates_count, paper_allocations, elapsed_ms,
                   throughput_per_sec, actor, created_at
            FROM replay_batches ORDER BY id DESC LIMIT %s
            """,
            (limit,),
        ).fetchall()


@router.get("/batches/{batch_id}")
def get_batch(batch_id: int, _user=Depends(allow())):
    with transaction() as conn:
        detail = batch_detail(conn, batch_id)
    if detail is None:
        raise DomainError(404, "Replay batch not found")
    return detail


@router.get("/orders")
def list_order_results(limit: int = Query(500, ge=1, le=5000),
                      verdict: str | None = Query(None, pattern="^(released|hold|certified)$"),
                      _user=Depends(allow())):
    """Read back the latest replay verdict for every (or a filtered) order."""
    with transaction() as conn:
        if verdict:
            return conn.execute(
                """
                SELECT l.order_code, l.paper_class, l.verdict, l.model_finding,
                       l.predicted_fog, l.upper_fog, l.strip_observed, l.strip_passed,
                       l.prior_certified, l.training_sha256, l.reason, l.updated_at,
                       h.cohort
                FROM replay_latest l
                LEFT JOIN history_orders h ON h.code = l.order_code
                WHERE l.verdict=%s
                ORDER BY l.order_code LIMIT %s
                """,
                (verdict, limit),
            ).fetchall()
        return conn.execute(
            """
            SELECT l.order_code, l.paper_class, l.verdict, l.model_finding,
                   l.predicted_fog, l.upper_fog, l.strip_observed, l.strip_passed,
                   l.prior_certified, l.training_sha256, l.reason, l.updated_at,
                   h.cohort
            FROM replay_latest l
            LEFT JOIN history_orders h ON h.code = l.order_code
            ORDER BY l.order_code LIMIT %s
            """,
            (limit,),
        ).fetchall()


@router.get("/orders/{code}")
def get_order_result(code: str, _user=Depends(allow())):
    """Read the latest replay verdict back on the original re-photo order."""
    with transaction() as conn:
        replay = latest_result(conn, code)
        if replay is None:
            raise DomainError(404, "No replay result for this order")
        history_order = conn.execute(
            "SELECT * FROM history_orders WHERE code=%s", (code,)
        ).fetchone()
        trial = conn.execute(
            """
            SELECT code, room, current_serial, candidate_serial, paper_batch, opened_by
            FROM filter_trials WHERE code=%s
            """,
            (code,),
        ).fetchone()
        release = conn.execute(
            "SELECT * FROM filter_releases WHERE trial=%s", (code,)
        ).fetchone()
        allocation = conn.execute(
            "SELECT * FROM paper_allocations WHERE order_code=%s", (code,)
        ).fetchone()
        latest_batch = conn.execute(
            "SELECT id,label,rule_version,throughput_per_sec,created_at "
            "FROM replay_batches WHERE id=%s", (replay["batch_id"],)
        ).fetchone()
    return {
        "order_code": code,
        "replay": dict(replay),
        "batch": dict(latest_batch) if latest_batch else None,
        "history_order": dict(history_order) if history_order else None,
        "trial": dict(trial) if trial else None,
        "release_certificate": dict(release) if release else None,
        "paper_allocation": dict(allocation) if allocation else None,
    }
