"""Integration checks for the batch replay engine against PostgreSQL.

Runs only when DATABASE_URL points at a migrated, seeded database (the docker
backend environment provides one).  All fixtures use the ``PYTEST-`` prefix and
are removed afterwards.
"""
import hashlib
import json
import os

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg.rows import dict_row  # noqa: E402
from psycopg.types.json import Jsonb  # noqa: E402

from domain.replay import ReplayOrder, replay_orders  # noqa: E402
from domain.principal_response import fingerprint  # noqa: E402
from domain.photometric_evidence import references  # noqa: E402

DATABASE_URL = os.environ.get("DATABASE_URL")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="DATABASE_URL is not configured")

PREFIX = "PYTEST-"


@pytest.fixture(scope="module")
def conn():
    connection = psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=5)
    try:
        connection.execute("SELECT 1 FROM users WHERE username='operator'")
        connection.execute("SELECT 1 FROM darkrooms WHERE code='RED-HALL'")
        connection.execute("SELECT 1 FROM paper_batches WHERE batch='RC-J08'")
    except Exception as exc:  # pragma: no cover - environment without seed
        connection.close()
        pytest.skip(f"seeded darkroom database unavailable: {exc}")
    yield connection
    connection.close()


def _cleanup(connection):
    connection.execute("DELETE FROM replay_latest WHERE order_code LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM replay_order_results WHERE order_code LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM replay_batches WHERE label LIKE 'pytest-%'")
    connection.execute("DELETE FROM paper_allocations WHERE order_code LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM filter_releases WHERE trial LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM jobs WHERE payload->>'trial' LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM paper_exposures WHERE trial LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM photometer_runs WHERE trial LIKE %s", (PREFIX + "%",))
    connection.execute("DELETE FROM filter_trials WHERE code LIKE %s", (PREFIX + "%",))
    connection.commit()


def _cert_hash(connection, code):
    row = connection.execute(
        "SELECT trial,job_id,exposure,seating_ref,signed_by,signed_at "
        "FROM filter_releases WHERE trial=%s", (code,)
    ).fetchone()
    return hashlib.sha256(json.dumps(dict(row), sort_keys=True, default=str).encode()).hexdigest()


def test_replay_verdicts_cert_immutability_and_idempotent_paper(conn):
    _cleanup(conn)
    cert_code = PREFIX + "CERT"
    trap_code = PREFIX + "TRAP"
    safe_code = PREFIX + "SAFE"
    try:
        # Real signed certificate chain for the certified order.
        conn.execute(
            "INSERT INTO filter_trials(code,room,current_serial,candidate_serial,paper_batch,opened_by) "
            "VALUES(%s,'RED-HALL','R-OLD','R-NEW','RC-J08','operator')", (cert_code,))
        meter = conn.execute(
            "INSERT INTO photometer_runs(trial,meter_ref,blue,green,red,minutes) "
            "VALUES(%s,%s,0.30,0.22,2.0,6) RETURNING id",
            (cert_code, "MTR-" + cert_code)).fetchone()
        exposure = conn.execute(
            "INSERT INTO paper_exposures(trial,meter_run,control_ref,exposed_ref,"
            "control_density,exposed_density,inspected_by) "
            "VALUES(%s,%s,%s,%s,1.0,1.013,'operator') RETURNING id",
            (cert_code, meter["id"], "CTL-" + cert_code, "EXP-" + cert_code)).fetchone()
        old_sha = fingerprint(references(conn, "vc_rc"))
        job = conn.execute(
            "INSERT INTO jobs(kind,payload,status,result) VALUES('model_darkroom_fog',%s,'succeeded',%s) "
            "RETURNING id",
            (Jsonb({"trial": cert_code, "meter": meter["id"]}),
             Jsonb({"trial": cert_code, "photometer": meter["id"], "finding": "ready",
                    "training_sha256": old_sha}))).fetchone()
        conn.execute(
            "INSERT INTO filter_releases(trial,job_id,exposure,seating_ref,signed_by) "
            "VALUES(%s,%s,%s,%s,'admin')",
            (cert_code, job["id"], exposure["id"], "SEAT-" + cert_code))
        conn.commit()
        cert_hash_before = _cert_hash(conn, cert_code)

        orders = [
            ReplayOrder(code=trap_code, paper_class="vc_rc", paper_batch="RC-J08",
                        blue=1.10, green=0.30, red=3.0, minutes=10, observed_fog=0.056),
            ReplayOrder(code=safe_code, paper_class="vc_rc", paper_batch="RC-J08",
                        blue=0.30, green=0.22, red=2.0, minutes=6, observed_fog=0.013),
            ReplayOrder(code=cert_code, paper_class="vc_rc", paper_batch="RC-J08",
                        blue=0.30, green=0.22, red=2.0, minutes=6, observed_fog=0.013,
                        prior_certified=True),
        ]
        report1 = replay_orders(conn, orders, label="pytest-db-1", actor="pytest", source="payload")
        conn.commit()
        report2 = replay_orders(conn, orders, label="pytest-db-2", actor="pytest", source="payload")
        conn.commit()

        by_code = {o["order_code"]: o for o in report1["orders"]}
        assert by_code[trap_code]["verdict"] == "hold"
        assert by_code[trap_code]["model_finding"] == "hold"
        assert by_code[safe_code]["verdict"] == "released"
        assert by_code[cert_code]["verdict"] == "certified"
        assert report1["false_release"] == 0
        assert report1["throughput_per_sec"] >= 125

        # Signed certificate was not rewritten by either replay run.
        assert _cert_hash(conn, cert_code) == cert_hash_before
        release = conn.execute("SELECT * FROM filter_releases WHERE trial=%s", (cert_code,)).fetchone()
        assert release["signed_by"] == "admin"
        job_sha = conn.execute(
            "SELECT result->>'training_sha256' AS sha FROM jobs WHERE id=%s", (job["id"],)
        ).fetchone()["sha"]
        assert job_sha == old_sha

        # One paper allocation per order and no duplicated coupon exposures.
        alloc_count = conn.execute(
            "SELECT count(*) AS n FROM paper_allocations WHERE order_code = ANY(%s)",
            ([trap_code, safe_code, cert_code],)).fetchone()["n"]
        exposure_count = conn.execute(
            "SELECT count(*) AS n FROM paper_exposures WHERE trial = ANY(%s)",
            ([trap_code, safe_code, cert_code],)).fetchone()["n"]
        assert alloc_count == 3
        assert exposure_count == 1

        # Latest readback reflects the retried run with identical verdicts.
        latest = {r["order_code"]: r["verdict"] for r in conn.execute(
            "SELECT order_code,verdict FROM replay_latest WHERE order_code = ANY(%s)",
            ([trap_code, safe_code, cert_code],))}
        assert latest == {trap_code: "hold", safe_code: "released", cert_code: "certified"}
        assert report2["batch_id"] != report1["batch_id"]
    finally:
        _cleanup(conn)
