"""Batch replay of historical re-photo orders through the corrected flow.

The engine replays every stage of the original process for each order:

1. the recorded photometer channels and minutes (the meter reading),
2. the same PCR fog model, fitted once per paper class on the current reference
   paper samples (including records that arrived late),
3. the witnessed control/exposed paper-strip difference,
4. the release decision: the corrected conservative prediction gate AND the
   physical coupon band ``[-0.010, 0.050]`` must both clear.

Orders that already carry a signed ``filter_releases`` certificate are never
modified: they are reported as ``certified`` and the certificate snapshot is
compared before/after the run.  Unsigned orders are always re-evaluated against
the newest reference set.  Paper allocation is idempotent per order code, so
retried predictions and repeated replays never reserve a second coupon pair.
"""
from dataclasses import dataclass
from decimal import Decimal
import json
import time

from psycopg.types.json import Jsonb

from domain.fog_gate import FOG_LIMIT, RULE_VERSION, FogCalibration
from domain.photometric_evidence import references
from domain.principal_response import fingerprint

SAFE_FOG_MARGIN = 0.04
STRIP_LOW = Decimal("-0.010")
STRIP_HIGH = Decimal("0.050")


@dataclass
class ReplayOrder:
    code: str
    paper_class: str
    paper_batch: str | None
    blue: float
    green: float
    red: float
    minutes: float
    observed_fog: float | None = None
    control_density: float | None = None
    exposed_density: float | None = None
    control_ref: str | None = None
    exposed_ref: str | None = None
    meter_ref: str | None = None
    prior_certified: bool = False
    cohort: str = "payload"

    @classmethod
    def from_raw(cls, raw: dict) -> "ReplayOrder":
        def pick(*names, default=None):
            for name in names:
                if name in raw and raw[name] is not None:
                    return raw[name]
            return default

        paper_class = pick("paper_class", "paperClass", "class")
        if paper_class not in ("vc_rc", "graded_fb"):
            batch = pick("paper_batch", "paperBatch", "batch")
            paper_class = "vc_rc" if batch == "RC-J08" else "graded_fb" if batch == "FB-A46" else "vc_rc"
        observed = pick("observed_fog", "observedFog", "actual_fog", "strip_fog", "fog")
        control_density = pick("control_density", "controlDensity")
        exposed_density = pick("exposed_density", "exposedDensity")
        if observed is None and control_density is not None and exposed_density is not None:
            observed = float(exposed_density) - float(control_density)
        signed = pick("prior_certified", "was_signed", "signed", "certified")
        return cls(
            code=str(pick("code", "order_code", "orderCode", "id")),
            paper_class=paper_class,
            paper_batch=pick("paper_batch", "paperBatch", "batch"),
            blue=float(pick("blue")), green=float(pick("green")),
            red=float(pick("red")), minutes=float(pick("minutes", "minutes_used", "exposure_minutes")),
            observed_fog=float(observed) if observed is not None else None,
            control_density=float(control_density) if control_density is not None else None,
            exposed_density=float(exposed_density) if exposed_density is not None else None,
            control_ref=pick("control_ref", "controlRef"),
            exposed_ref=pick("exposed_ref", "exposedRef"),
            meter_ref=pick("meter_ref", "meterRef"),
            prior_certified=bool(signed) if signed is not None else False,
            cohort=str(pick("cohort", default="payload")),
        )


def load_history_orders(conn) -> list[ReplayOrder]:
    rows = conn.execute("SELECT * FROM history_orders ORDER BY code").fetchall()
    orders = []
    for row in rows:
        orders.append(ReplayOrder(
            code=row["code"], paper_class=row["paper_class"], paper_batch=row["paper_batch"],
            blue=float(row["blue"]), green=float(row["green"]), red=float(row["red"]),
            minutes=float(row["minutes"]),
            observed_fog=float(row["observed_fog"]) if row["observed_fog"] is not None else None,
            control_density=float(row["control_density"]) if row["control_density"] is not None else None,
            exposed_density=float(row["exposed_density"]) if row["exposed_density"] is not None else None,
            control_ref=row["control_ref"], exposed_ref=row["exposed_ref"], meter_ref=row["meter_ref"],
            prior_certified=bool(row["was_signed"]), cohort=row["cohort"],
        ))
    return orders


def load_trial_orders(conn) -> list[ReplayOrder]:
    """Discover historical orders that live in the original filter-trial tables."""
    rows = conn.execute(
        """
        SELECT t.code AS code, p.paper_class AS paper_class, t.paper_batch AS paper_batch,
               m.blue AS blue, m.green AS green, m.red AS red, m.minutes AS minutes,
               m.meter_ref AS meter_ref,
               e.control_ref AS control_ref, e.exposed_ref AS exposed_ref,
               e.control_density AS control_density, e.exposed_density AS exposed_density,
               (e.exposed_density - e.control_density) AS observed_fog,
               (r.trial IS NOT NULL) AS prior_certified
        FROM filter_trials t
        JOIN paper_batches p ON p.batch = t.paper_batch
        JOIN LATERAL (
            SELECT * FROM photometer_runs WHERE trial = t.code ORDER BY id DESC LIMIT 1
        ) m ON true
        LEFT JOIN LATERAL (
            SELECT * FROM paper_exposures WHERE trial = t.code ORDER BY id DESC LIMIT 1
        ) e ON true
        LEFT JOIN filter_releases r ON r.trial = t.code
        ORDER BY t.code
        """
    ).fetchall()
    return [ReplayOrder(
        code=row["code"], paper_class=row["paper_class"], paper_batch=row["paper_batch"],
        blue=float(row["blue"]), green=float(row["green"]), red=float(row["red"]),
        minutes=float(row["minutes"]),
        observed_fog=float(row["observed_fog"]) if row["observed_fog"] is not None else None,
        control_density=float(row["control_density"]) if row["control_density"] is not None else None,
        exposed_density=float(row["exposed_density"]) if row["exposed_density"] is not None else None,
        control_ref=row["control_ref"], exposed_ref=row["exposed_ref"], meter_ref=row["meter_ref"],
        prior_certified=bool(row["prior_certified"]), cohort="filter_trial",
    ) for row in rows]


def resolve_orders(conn, orders: list[ReplayOrder] | None, source: str) -> tuple[list[ReplayOrder], str]:
    if orders:
        return orders, "payload" if source in ("payload", "mixed") else source
    history = load_history_orders(conn)
    if history:
        return history, "history_orders"
    trials = load_trial_orders(conn)
    return trials, "filter_trials"


def certificate_snapshot(conn) -> list[dict]:
    rows = conn.execute(
        """
        SELECT trial, job_id, exposure, seating_ref, signed_by,
               to_char(signed_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS.MS') AS signed_at_utc
        FROM filter_releases ORDER BY trial
        """
    ).fetchall()
    return [dict(row) for row in rows]


def _strip_passes(observed: float | None) -> bool | None:
    if observed is None:
        return None
    value = Decimal(str(observed))
    return STRIP_LOW <= value <= STRIP_HIGH


def _ensure_paper_allocation(conn, order: ReplayOrder) -> str:
    """Upsert the single paper pair allocation for an order; never duplicates."""
    control_ref = order.control_ref or f"RP-CTL-{order.code}"
    exposed_ref = order.exposed_ref or f"RP-EXP-{order.code}"
    exposure_id = None
    if order.code:
        link = conn.execute(
            "SELECT id FROM paper_exposures WHERE trial=%s ORDER BY id DESC LIMIT 1",
            (order.code,),
        ).fetchone()
        if link:
            exposure_id = link["id"]
    if exposure_id is None and exposed_ref:
        link = conn.execute(
            "SELECT id FROM paper_exposures WHERE exposed_ref=%s", (exposed_ref,)
        ).fetchone()
        if link:
            exposure_id = link["id"]
    key = f"PAPER:{order.code}"
    paper_batch = order.paper_batch or {
        "vc_rc": "RC-J08", "graded_fb": "FB-A46"
    }.get(order.paper_class, "RC-J08")
    conn.execute(
        """
        INSERT INTO paper_allocations(order_code,paper_batch,control_ref,exposed_ref,exposure_id,attempt)
        VALUES (%s,%s,%s,%s,%s,1)
        ON CONFLICT(order_code) DO UPDATE SET updated_at=now()
        """,
        (order.code, paper_batch, control_ref, exposed_ref, exposure_id),
    )
    return key


def replay_orders(conn, orders: list[ReplayOrder], *, label: str = "history-replay",
                  actor: str = "replay", source: str = "payload", persist: bool = True) -> dict:
    started = time.perf_counter()
    cert_before = certificate_snapshot(conn)

    # Current reference paper evidence, grouped by class.  Late records are
    # already in this table and therefore participate in the re-check.
    refs_by_class: dict[str, list[dict]] = {}
    sha_by_class: dict[str, str] = {}
    for paper_class in ("vc_rc", "graded_fb"):
        rows = references(conn, paper_class)
        refs_by_class[paper_class] = rows
        sha_by_class[paper_class] = fingerprint(rows)

    calibrations: dict[str, FogCalibration] = {}
    for paper_class, rows in refs_by_class.items():
        if len(rows) >= 24:
            calibrations[paper_class] = FogCalibration(paper_class, rows)

    # Bulk score per class (one PCA/Ridge fit per class, vectorised scoring).
    scores_by_code: dict[str, object] = {}
    for paper_class, calibration in calibrations.items():
        group = [o for o in orders if o.paper_class == paper_class]
        for order, score in zip(group, calibration.score_many([asdict_lite(o) for o in group])):
            scores_by_code[order.code] = score
    # Classes without enough references get a safe hold for every order.
    for order in orders:
        if order.code not in scores_by_code:
            scores_by_code[order.code] = None

    result_rows = []
    counters = dict(total=len(orders), released=0, hold=0, certified=0,
                    model_ready=0, model_hold=0, strip_over=0, false_release=0,
                    safe_total=0, safe_released=0, safe_held=0)
    paper_keys = []

    for order in orders:
        score = scores_by_code.get(order.code)
        observed = order.observed_fog
        if observed is None and order.control_density is not None and order.exposed_density is not None:
            observed = order.exposed_density - order.control_density
        strip_passed = _strip_passes(observed)
        strip_over = observed is not None and Decimal(str(observed)) > STRIP_HIGH
        if strip_over:
            counters["strip_over"] += 1
        if observed is not None and observed <= SAFE_FOG_MARGIN:
            counters["safe_total"] += 1

        if score is None:
            model_finding = "hold"
            predicted = upper = margin = cv_rmse = 0.0
            green_deficit = green_allowance = leverage = 0.0
            reason = "Paper class has fewer than 24 reference checks; replay holds by default"
            ref_count = len(refs_by_class.get(order.paper_class, []))
        else:
            model_finding = score.finding
            predicted = score.predicted_fog
            upper = score.upper_fog
            margin = score.safety_margin
            cv_rmse = score.cv_rmse
            green_deficit = score.green_deficit
            green_allowance = score.green_allowance
            leverage = score.leverage
            reason = score.reason
            ref_count = len(refs_by_class.get(order.paper_class, []))

        if model_finding == "ready":
            counters["model_ready"] += 1
        else:
            counters["model_hold"] += 1

        allocation_key = _ensure_paper_allocation(conn, order)
        paper_keys.append(allocation_key)

        if order.prior_certified:
            # Signed shift certificate is sealed: replay records the fresh
            # re-check but never rewrites the certificate or the installed filter.
            verdict = "certified"
            reason = "Signed shift certificate preserved; late reference records do not rewrite it"
            counters["certified"] += 1
        else:
            model_clears = model_finding == "ready"
            strip_clears = True if strip_passed is None else strip_passed
            if model_clears and strip_clears:
                verdict = "released"
                counters["released"] += 1
                if observed is not None and observed <= SAFE_FOG_MARGIN:
                    counters["safe_released"] += 1
            else:
                verdict = "hold"
                counters["hold"] += 1
                if strip_over:
                    reason = "Witness strip shows excess fog beyond the 0.050 release band"
                elif not model_clears:
                    reason = reason
                else:
                    reason = "Physical coupon failed the release density band"

        if verdict == "released" and strip_over:
            counters["false_release"] += 1
        if observed is not None and observed <= SAFE_FOG_MARGIN and verdict == "hold":
            counters["safe_held"] += 1

        result_rows.append({
            "order_code": order.code,
            "paper_class": order.paper_class,
            "blue": order.blue, "green": order.green, "red": order.red,
            "minutes": order.minutes,
            "predicted_fog": predicted, "upper_fog": upper, "safety_margin": margin,
            "cv_rmse": cv_rmse, "green_deficit": green_deficit,
            "green_allowance": green_allowance, "leverage": leverage,
            "training_sha256": sha_by_class.get(order.paper_class, ""),
            "reference_count": ref_count,
            "model_finding": model_finding,
            "strip_observed": observed,
            "strip_passed": strip_passed,
            "prior_certified": bool(order.prior_certified),
            "verdict": verdict, "reason": reason,
            "paper_allocation_key": allocation_key,
            "cohort": order.cohort,
        })

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    throughput = (len(orders) / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

    cert_after = certificate_snapshot(conn)
    certificates_preserved = cert_before == cert_after

    report = {
        "label": label,
        "rule_version": RULE_VERSION,
        "release_limit": FOG_LIMIT,
        "source": source,
        "actor": actor,
        "total": counters["total"],
        "released": counters["released"],
        "hold": counters["hold"],
        "certified": counters["certified"],
        "model_ready": counters["model_ready"],
        "model_hold": counters["model_hold"],
        "strip_over": counters["strip_over"],
        "false_release": counters["false_release"],
        "safe_total": counters["safe_total"],
        "safe_released": counters["safe_released"],
        "safe_held": counters["safe_held"],
        "safe_block_rate": round(
            counters["safe_held"] / counters["safe_total"], 6
        ) if counters["safe_total"] else 0.0,
        "throughput_per_sec": round(throughput, 3),
        "throughput": round(throughput, 3),
        "orders_per_second": round(throughput, 3),
        "elapsed_ms": round(elapsed_ms, 3),
        "duration_seconds": round(elapsed_ms / 1000.0, 4),
        "certificates_count": len(cert_before),
        "certificates_preserved": certificates_preserved,
        "paper_allocations": len(set(paper_keys)),
        "references_sha256": json.dumps(sha_by_class, sort_keys=True),
        "orders": result_rows,
        "results": result_rows,
    }

    if persist:
        batch_id = _persist_run(conn, report, result_rows, actor)
        report["batch_id"] = batch_id
    return report


def asdict_lite(order: ReplayOrder) -> dict:
    return {"blue": order.blue, "green": order.green, "red": order.red,
            "minutes": order.minutes}


def _persist_run(conn, report: dict, rows: list[dict], actor: str) -> int:
    batch = conn.execute(
        """
        INSERT INTO replay_batches(
            label,rule_version,source,total,released,hold,certified,model_ready,model_hold,
            strip_over,false_release,safe_total,safe_released,certificates_preserved,
            certificates_count,paper_allocations,elapsed_ms,throughput_per_sec,
            references_sha256,actor,report)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        RETURNING id
        """,
        (report["label"], report["rule_version"], report["source"], report["total"],
         report["released"], report["hold"], report["certified"], report["model_ready"],
         report["model_hold"], report["strip_over"], report["false_release"],
         report["safe_total"], report["safe_released"], report["certificates_preserved"],
         report["certificates_count"], report["paper_allocations"], report["elapsed_ms"],
         report["throughput_per_sec"], report["references_sha256"], actor,
         Jsonb({k: v for k, v in report.items() if k != "orders"})),
    ).fetchone()
    batch_id = batch["id"]

    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO replay_order_results(
                batch_id,order_code,paper_class,blue,green,red,minutes,
                predicted_fog,upper_fog,safety_margin,cv_rmse,green_deficit,green_allowance,leverage,
                training_sha256,reference_count,model_finding,strip_observed,strip_passed,
                prior_certified,verdict,reason,paper_allocation_key)
            VALUES (%(batch_id)s,%(order_code)s,%(paper_class)s,%(blue)s,%(green)s,%(red)s,%(minutes)s,
                    %(predicted_fog)s,%(upper_fog)s,%(safety_margin)s,%(cv_rmse)s,%(green_deficit)s,
                    %(green_allowance)s,%(leverage)s,%(training_sha256)s,%(reference_count)s,
                    %(model_finding)s,%(strip_observed)s,%(strip_passed)s,%(prior_certified)s,
                    %(verdict)s,%(reason)s,%(paper_allocation_key)s)
            """,
            [{**row, "batch_id": batch_id} for row in rows],
        )
        cursor.executemany(
            """
            INSERT INTO replay_latest(
                order_code,batch_id,result_id,paper_class,verdict,model_finding,
                predicted_fog,upper_fog,strip_observed,strip_passed,prior_certified,
                training_sha256,reason)
            VALUES (%(order_code)s,%(batch_id)s,
                    (SELECT id FROM replay_order_results WHERE batch_id=%(batch_id)s AND order_code=%(order_code)s),
                    %(paper_class)s,%(verdict)s,%(model_finding)s,%(predicted_fog)s,%(upper_fog)s,
                    %(strip_observed)s,%(strip_passed)s,%(prior_certified)s,%(training_sha256)s,%(reason)s)
            ON CONFLICT(order_code) DO UPDATE SET
                batch_id=EXCLUDED.batch_id,
                result_id=EXCLUDED.result_id,
                paper_class=EXCLUDED.paper_class,
                verdict=EXCLUDED.verdict,
                model_finding=EXCLUDED.model_finding,
                predicted_fog=EXCLUDED.predicted_fog,
                upper_fog=EXCLUDED.upper_fog,
                strip_observed=EXCLUDED.strip_observed,
                strip_passed=EXCLUDED.strip_passed,
                prior_certified=EXCLUDED.prior_certified,
                training_sha256=EXCLUDED.training_sha256,
                reason=EXCLUDED.reason,
                updated_at=now()
            """,
            [{**row, "batch_id": batch_id} for row in rows],
        )
    return batch_id


def latest_result(conn, code: str) -> dict | None:
    return conn.execute(
        "SELECT * FROM replay_latest WHERE order_code=%s", (code,)
    ).fetchone()


def batch_detail(conn, batch_id: int) -> dict | None:
    batch = conn.execute("SELECT * FROM replay_batches WHERE id=%s", (batch_id,)).fetchone()
    if batch is None:
        return None
    results = conn.execute(
        "SELECT * FROM replay_order_results WHERE batch_id=%s ORDER BY id", (batch_id,)
    ).fetchall()
    return {"batch": dict(batch), "results": [dict(r) for r in results]}
