"""Deterministic synthetic corpus for the 500-order historical replay.

The corpus mirrors the classroom data law in :mod:`domain.seed` but adds the
failure cohort described by the task: boundary orders whose green channel
reads low (meter drift) while the witness strip still develops excess fog.
A small cohort carries already-signed shift certificates, and a final batch of
reference paper samples represents records that arrive after those signatures.

All identifiers are stable so the generator is safe to re-run (INSERT ... ON
CONFLICT DO NOTHING) and every generated order has a complete original-flow
chain: trial -> photometer run -> paper coupon pair -> (for signed orders)
model job + filter release certificate.
"""
from random import Random

from psycopg.types.json import Jsonb

from domain.principal_response import assess
from domain.seed import seed as seed_base

HISTORY_COUNT = 500
TRAP_COUNT = 56
SIGNED_COUNT = 12
LATE_PER_CLASS = 12
DEFAULT_SEED = 20261208

PAPER_BY_INDEX = ("vc_rc", "graded_fb")
BATCH_BY_CLASS = {"vc_rc": "RC-J08", "graded_fb": "FB-A46"}


def _fog_law(paper_class, blue, green, red, minutes):
    level = 1.0 if paper_class == "vc_rc" else 0.76
    return level * minutes * (0.006 * blue + 0.002 * green + 0.00035 * red)


def _trap_order(rng, paper_class, index):
    """Boundary order with an under-reported green channel and an over-fog strip."""
    for _ in range(300):
        leak = rng.uniform(0.3, 2.2)
        blue_true = leak + rng.uniform(0.01, 0.08)
        green_true = 0.65 * leak + rng.uniform(0.07, 0.24)
        red = rng.uniform(1.0, 5.8)
        minutes = rng.choice((6, 8, 10))
        truth = _fog_law(paper_class, blue_true, green_true, red, minutes)
        if 0.0505 <= truth <= 0.078:
            break
    green_reported = round(green_true * rng.uniform(0.40, 0.72), 4)
    blue_reported = round(blue_true * rng.uniform(0.98, 1.02), 4)
    observed = round(max(0.0, truth + rng.uniform(-0.0015, 0.0015)), 5)
    return {
        "blue": blue_reported, "green": green_reported, "red": round(red, 4),
        "minutes": minutes, "observed_fog": observed, "trap": True,
    }


def _regular_order(rng, paper_class, index):
    if rng.random() < 0.72:
        leak = rng.uniform(0.08, 1.25)  # mostly clearly-safe operating region
    else:
        leak = rng.uniform(0.08, 2.7)  # full historical spread, same envelope as references
    blue = round(leak + rng.uniform(0.01, 0.08), 4)
    green = round(0.65 * leak + rng.uniform(0.07, 0.24), 4)
    red = round(rng.uniform(1.0, 5.8), 4)
    minutes = (4, 6, 8, 10)[index % 4]
    truth = _fog_law(paper_class, blue, green, red, minutes)
    observed = round(max(0.0, truth + rng.uniform(-0.002, 0.002)), 5)
    return {"blue": blue, "green": green, "red": red, "minutes": minutes,
            "observed_fog": observed, "trap": False}


def _signed_order(rng, paper_class, index):
    """A safely signed historical certificate; strip difference stays near 0.013."""
    blue = round(rng.uniform(0.22, 0.42), 4)
    green = round(rng.uniform(0.14, 0.30), 4)
    red = round(rng.uniform(1.2, 2.6), 4)
    minutes = rng.choice((6, 8))
    observed = round(rng.uniform(0.0115, 0.0145), 5)
    return {"blue": blue, "green": green, "red": red, "minutes": minutes,
            "observed_fog": observed, "trap": False}


def build_orders(count=HISTORY_COUNT, seed=DEFAULT_SEED):
    rng = Random(seed)
    orders = []
    signed_start = TRAP_COUNT
    signed_end = TRAP_COUNT + SIGNED_COUNT
    for i in range(count):
        paper_class = PAPER_BY_INDEX[i % 2]
        code = f"HIST-{seed % 10000:04d}-{i + 1:04d}"
        if i < TRAP_COUNT:
            body = _trap_order(rng, paper_class, i)
            cohort = "edge_low_green"
        elif signed_start <= i < signed_end:
            body = _signed_order(rng, paper_class, i)
            cohort = "signed_cert"
        else:
            body = _regular_order(rng, paper_class, i)
            cohort = "regular"
        control_density = round(rng.uniform(0.90, 1.10), 4)
        exposed_density = round(min(3.0, control_density + body["observed_fog"]), 4)
        orders.append({
            "code": code,
            "room": "RED-HALL",
            "paper_batch": BATCH_BY_CLASS[paper_class],
            "paper_class": paper_class,
            "cohort": cohort,
            **body,
            "control_density": control_density,
            "exposed_density": exposed_density,
            "meter_ref": f"MTR-{code}",
            "control_ref": f"CTL-{code}",
            "exposed_ref": f"EXP-{code}",
            "was_signed": cohort == "signed_cert",
            "cert_seating_ref": f"SEAT-{code}" if cohort == "signed_cert" else None,
            "cert_signed_by": "admin" if cohort == "signed_cert" else None,
        })
    return orders


def insert_late_references(conn, seed=DEFAULT_SEED, per_class=LATE_PER_CLASS):
    """Insert reference paper samples that arrived after the signed certificates."""
    rng = Random(seed + 991)
    rows = []
    for paper_class in PAPER_BY_INDEX:
        level = 1.0 if paper_class == "vc_rc" else 0.76
        for j in range(per_class):
            leak = rng.uniform(0.1, 2.4)
            blue = round(leak + rng.uniform(0.01, 0.08), 4)
            green = round(0.65 * leak + rng.uniform(0.07, 0.24), 4)
            red = round(rng.uniform(1.0, 5.8), 4)
            minutes = (4, 6, 8, 10)[j % 4]
            fog = round(max(0.0, level * minutes * (0.006 * blue + 0.002 * green
                                                    + 0.00035 * red)
                             + rng.uniform(-0.002, 0.002)), 5)
            rows.append((f"LATE-{paper_class}-{j:03d}", paper_class,
                          blue, green, red, minutes, fog))
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO photometry_reference(sample_ref,paper_class,blue,green,red,minutes,measured_fog)
            VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(sample_ref) DO NOTHING
            """,
            rows,
        )
    return len(rows)


def ensure_history_dataset(conn, count=HISTORY_COUNT, seed=DEFAULT_SEED,
                           with_late_refs=True, actor="operator", admin="admin"):
    """Create the 500-order corpus and its original-flow chain. Returns orders."""
    seed_base(conn)  # idempotent darkroom/filter/batch/base-reference setup
    existing = conn.execute("SELECT count(*) AS n FROM history_orders").fetchone()["n"]
    orders = build_orders(count=count, seed=seed)

    if existing == 0:
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO history_orders(
                    code,room,paper_batch,paper_class,cohort,blue,green,red,minutes,
                    meter_ref,control_ref,exposed_ref,control_density,exposed_density,
                    observed_fog,was_signed,cert_seating_ref,cert_signed_by,cert_signed_at)
                VALUES (%(code)s,%(room)s,%(paper_batch)s,%(paper_class)s,%(cohort)s,%(blue)s,%(green)s,%(red)s,%(minutes)s,
                        %(meter_ref)s,%(control_ref)s,%(exposed_ref)s,%(control_density)s,%(exposed_density)s,
                        %(observed_fog)s,%(was_signed)s,%(cert_seating_ref)s,%(cert_signed_by)s,
                        CASE WHEN %(was_signed)s THEN now() - interval '3 days' ELSE NULL END)
                ON CONFLICT(code) DO NOTHING
                """,
                orders,
            )

        for order in orders:
            conn.execute(
                """
                INSERT INTO filter_trials(code,room,current_serial,candidate_serial,paper_batch,opened_by)
                VALUES (%s,'RED-HALL','R-OLD','R-NEW',%s,%s)
                ON CONFLICT(code) DO NOTHING
                """,
                (order["code"], order["paper_batch"], actor),
            )
            meter = conn.execute(
                """
                INSERT INTO photometer_runs(trial,meter_ref,blue,green,red,minutes)
                VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(meter_ref) DO NOTHING RETURNING id
                """,
                (order["code"], order["meter_ref"], order["blue"], order["green"],
                 order["red"], order["minutes"]),
            ).fetchone()
            meter_id = meter["id"] if meter else conn.execute(
                "SELECT id FROM photometer_runs WHERE meter_ref=%s", (order["meter_ref"],)
            ).fetchone()["id"]

            exposure = conn.execute(
                """
                INSERT INTO paper_exposures(trial,meter_run,control_ref,exposed_ref,
                                            control_density,exposed_density,inspected_by)
                VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(exposed_ref) DO NOTHING RETURNING id
                """,
                (order["code"], meter_id, order["control_ref"], order["exposed_ref"],
                 order["control_density"], order["exposed_density"], actor),
            ).fetchone()
            if exposure:
                exposure_id = exposure["id"]
            else:
                exposure_id = conn.execute(
                    "SELECT id FROM paper_exposures WHERE exposed_ref=%s",
                    (order["exposed_ref"],),
                ).fetchone()["id"]

            if order["was_signed"]:
                refs = conn.execute(
                    "SELECT * FROM photometry_reference WHERE paper_class=%s ORDER BY sample_ref LIMIT 500",
                    (order["paper_class"],),
                ).fetchall()
                reading = {"blue": order["blue"], "green": order["green"],
                           "red": order["red"], "minutes": order["minutes"]}
                estimate = assess(refs, reading)
                job = conn.execute(
                    "INSERT INTO jobs(kind,payload,status,result,completed_at) "
                    "VALUES ('model_darkroom_fog',%s,'succeeded',%s,now()-interval '3 days') RETURNING id",
                    (Jsonb({"trial": order["code"], "meter": meter_id}), Jsonb(estimate)),
                ).fetchone()
                conn.execute(
                    """
                    INSERT INTO filter_releases(trial,job_id,exposure,seating_ref,signed_by,signed_at)
                    VALUES (%s,%s,%s,%s,%s,now()-interval '3 days')
                    ON CONFLICT(trial) DO NOTHING
                    """,
                    (order["code"], job["id"], exposure_id, order["cert_seating_ref"], admin),
                )

    if with_late_refs:
        insert_late_references(conn, seed=seed)
    return orders


def release_certificate_snapshot(conn):
    """Canonical, hashable snapshot of every signed shift certificate."""
    rows = conn.execute(
        """
        SELECT trial, job_id, exposure, seating_ref, signed_by,
               to_char(signed_at AT TIME ZONE 'UTC', 'YYYY-MM-DD HH24:MI:SS.MS') AS signed_at_utc
        FROM filter_releases ORDER BY trial
        """
    ).fetchall()
    return [dict(row) for row in rows]
