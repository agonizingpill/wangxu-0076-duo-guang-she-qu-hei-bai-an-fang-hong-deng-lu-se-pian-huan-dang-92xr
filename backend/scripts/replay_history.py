"""Replay 500 historical re-photo orders through the corrected darkroom flow.

Examples
--------
Run the built-in deterministic 500-order corpus (generates the historical
orders, a sealed-certificate subset and late reference samples on first run)::

    python -m scripts.replay_history

Replay an external fixture (JSON list, or ``{"orders": [...]}``; CSV also
accepted)::

    python -m scripts.replay_history --input /path/to/orders.json --label grader

The script prints one JSON report on stdout containing per-order verdicts and
the measured batch throughput.  Per-order results are persisted in
``replay_order_results`` / ``replay_latest`` and are readable back through
``GET /replay/orders/{code}`` and ``GET /filter-trials/{code}``.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

# Allow ``python scripts/replay_history.py`` as well as ``python -m scripts...``.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "scripts"

from core.bootstrap import migrate  # noqa: E402
from core.db import transaction  # noqa: E402
from domain.history_data import HISTORY_COUNT, DEFAULT_SEED, ensure_history_dataset  # noqa: E402
from domain.replay import (  # noqa: E402
    ReplayOrder,
    load_history_orders,
    load_trial_orders,
    replay_orders,
)
from scripts.seed_demo import demo  # noqa: E402


def load_orders_file(path: str) -> list[ReplayOrder]:
    text = Path(path).read_text(encoding="utf-8")
    if path.lower().endswith(".csv"):
        raw_rows = list(csv.DictReader(text.splitlines()))
    else:
        payload = json.loads(text)
        raw_rows = payload["orders"] if isinstance(payload, dict) and "orders" in payload else payload
    orders = []
    required = ("code", "blue", "green", "red", "minutes")
    for index, raw in enumerate(raw_rows, start=1):
        if not isinstance(raw, dict):
            raise SystemExit(f"input row {index} must be an object")
        missing = [name for name in required if raw.get(name) is None]
        if missing and not (raw.get("order_code") and all(
            raw.get(k) is not None for k in ("blue", "green", "red", "minutes")
        )):
            raise SystemExit(f"input row {index} is missing required fields: {missing}")
        if raw.get("code") is None and raw.get("order_code") is not None:
            raw = {**raw, "code": raw["order_code"]}
        orders.append(ReplayOrder.from_raw(raw))
    if not orders:
        raise SystemExit("input fixture contains no orders")
    return orders


def _count_table(conn, table: str) -> int:
    return conn.execute(f"SELECT count(*) AS n FROM {table}").fetchone()["n"]


def run(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Batch replay of historical re-photo orders")
    parser.add_argument("--input", help="JSON/CSV fixture with the historical orders")
    parser.add_argument("--count", type=int, default=HISTORY_COUNT, help="built-in corpus size")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--label", default="history-replay")
    parser.add_argument("--actor", default="replay-script")
    parser.add_argument("--no-late-refs", action="store_true",
                        help="do not add the late reference paper samples to the built-in corpus")
    parser.add_argument("--skip-demo", action="store_true",
                        help="do not (re)create demo users and base seed data")
    parser.add_argument("--no-idempotency-check", action="store_true",
                        help="skip the second replay used to verify paper-allocation idempotency")
    parser.add_argument("--generate", action="store_true",
                        help="force building the built-in deterministic 500-order corpus")
    parser.add_argument("--source", choices=("auto", "history", "trials"), default="auto",
                        help="where to read orders when no --input is given")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if a safety invariant is violated")
    parser.add_argument("--output", help="write the JSON report to this file as well as stdout")
    args = parser.parse_args(argv)

    migrate()
    if not args.skip_demo:
        demo()

    with transaction() as conn:
        source = "payload"
        if args.input:
            orders = load_orders_file(args.input)
        elif args.generate:
            print(f"[replay] building {args.count} deterministic historical orders "
                  f"(seed={args.seed})", file=sys.stderr)
            ensure_history_dataset(
                conn, count=args.count, seed=args.seed,
                with_late_refs=not args.no_late_refs,
            )
            orders = load_history_orders(conn)
            source = "history_orders"
        else:
            n_history = _count_table(conn, "history_orders")
            n_trials = conn.execute(
                "SELECT count(*) AS n FROM filter_trials t WHERE EXISTS ("
                "SELECT 1 FROM photometer_runs m WHERE m.trial=t.code)"
            ).fetchone()["n"]
            if args.source in ("auto", "history") and n_history > 0:
                orders = load_history_orders(conn)
                source = "history_orders"
            elif args.source == "trials" or n_trials > 0:
                orders = load_trial_orders(conn)
                source = "filter_trials"
            elif n_history > 0:
                orders = load_history_orders(conn)
                source = "history_orders"
            else:
                print(f"[replay] no persisted orders found; building {args.count} "
                      f"deterministic historical orders (seed={args.seed})", file=sys.stderr)
                ensure_history_dataset(
                    conn, count=args.count, seed=args.seed,
                    with_late_refs=not args.no_late_refs,
                )
                orders = load_history_orders(conn)
                source = "history_orders"
        print(f"[replay] loaded {len(orders)} orders from {source}", file=sys.stderr)

        paper_exposures_before = _count_table(conn, "paper_exposures")

        report = replay_orders(
            conn, orders, label=args.label, actor=args.actor, source=source, persist=True
        )
        primary_batch = report["batch_id"]
        allocations_after_primary = _count_table(conn, "paper_allocations")
        primary_verdicts = {row["order_code"]: row["verdict"] for row in report["orders"]}

        idempotency = None
        if not args.no_idempotency_check:
            # Retry the whole prediction/replay path: paper allocation must stay
            # one pair per order and the latest verdicts must not change.
            retry = replay_orders(
                conn, orders, label=f"{args.label}-retry", actor=args.actor,
                source=source, persist=True,
            )
            paper_exposures_after = _count_table(conn, "paper_exposures")
            allocations_after_retry = _count_table(conn, "paper_allocations")
            latest = conn.execute("SELECT order_code, verdict FROM replay_latest").fetchall()
            latest_verdicts = {row["order_code"]: row["verdict"] for row in latest}
            verdicts_identical = all(
                latest_verdicts.get(code) == verdict for code, verdict in primary_verdicts.items()
            )
            idempotency = {
                "retry_batch_id": retry["batch_id"],
                "paper_exposures_before": paper_exposures_before,
                "paper_exposures_after": paper_exposures_after,
                "paper_exposures_duplicated": paper_exposures_after != paper_exposures_before,
                "paper_allocations_after_primary": allocations_after_primary,
                "paper_allocations_after_retry": allocations_after_retry,
                "paper_allocations_duplicated_on_retry":
                    allocations_after_retry != allocations_after_primary,
                "paper_allocations_per_order":
                    round(allocations_after_retry / max(len(orders), 1), 4),
                "latest_verdicts_identical": verdicts_identical,
                "retry_throughput_per_sec": retry["throughput_per_sec"],
            }
            report["idempotency"] = idempotency

        checks = {
            "no_false_release_for_strip_over": report["false_release"] == 0,
            "throughput_at_least_125_per_sec": report["throughput_per_sec"] >= 125.0,
            "certificates_not_rewritten": report["certificates_preserved"],
            "safe_orders_not_mass_blocked": report["safe_block_rate"] <= 0.10,
            "paper_retry_idempotent": (idempotency is None or (
                not idempotency["paper_exposures_duplicated"]
                and not idempotency["paper_allocations_duplicated_on_retry"]
                and idempotency["latest_verdicts_identical"]
            )),
        }
        report["checks"] = checks
        report["all_checks_passed"] = all(checks.values())

    report_text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    print(report_text)
    if args.output:
        Path(args.output).write_text(report_text + "\n", encoding="utf-8")
    if args.strict and not report["all_checks_passed"]:
        print("[replay] safety checks failed: %s" %
              [name for name, ok in checks.items() if not ok], file=sys.stderr)
        return 1
    print(f"[replay] batch {primary_batch}: {report['total']} orders in "
          f"{report['elapsed_ms']} ms ({report['throughput_per_sec']}/s); "
          f"released={report['released']} hold={report['hold']} "
          f"certified={report['certified']}; false_release={report['false_release']}; "
          f"checks={'PASS' if report['all_checks_passed'] else 'FAIL'}", file=sys.stderr)
    return 0


def main():
    raise SystemExit(run())


if __name__ == "__main__":
    main()
