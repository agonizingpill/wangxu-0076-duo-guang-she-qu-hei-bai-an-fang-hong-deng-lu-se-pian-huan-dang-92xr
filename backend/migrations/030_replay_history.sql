-- Batch replay of historical re-photo orders.
-- history_orders is the canonical "原复照单" batch source: one row per historical
-- order with the three channel readings, exposure minutes and the witness-strip
-- density difference recorded by the original paper-exposure step.
CREATE TABLE history_orders (
    code text PRIMARY KEY CHECK (code ~ '^[A-Za-z0-9][A-Za-z0-9_.:-]{1,63}$'),
    room text NOT NULL DEFAULT 'RED-HALL' REFERENCES darkrooms(code),
    paper_batch text NOT NULL REFERENCES paper_batches(batch),
    paper_class text NOT NULL CHECK (paper_class IN ('graded_fb','vc_rc')),
    blue numeric(9,4) NOT NULL CHECK (blue >= 0 AND blue <= 100),
    green numeric(9,4) NOT NULL CHECK (green >= 0 AND green <= 100),
    red numeric(9,4) NOT NULL CHECK (red >= 0 AND red <= 100),
    minutes numeric(6,2) NOT NULL CHECK (minutes > 0 AND minutes <= 45),
    meter_ref text UNIQUE,
    control_ref text UNIQUE,
    exposed_ref text UNIQUE,
    control_density numeric(7,4) CHECK (control_density >= 0 AND control_density <= 3),
    exposed_density numeric(7,4) CHECK (exposed_density >= 0 AND exposed_density <= 3),
    observed_fog numeric(8,5),
    cohort text NOT NULL DEFAULT 'regular'
        CHECK (cohort IN ('regular','edge_low_green','signed_cert','payload')),
    was_signed boolean NOT NULL DEFAULT false,
    cert_seating_ref text,
    cert_signed_by text,
    cert_signed_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One row per whole-batch replay run, including the measured throughput.
CREATE TABLE replay_batches (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    label text NOT NULL,
    rule_version text NOT NULL,
    source text NOT NULL DEFAULT 'history_orders'
        CHECK (source IN ('history_orders','filter_trials','payload','mixed')),
    total int NOT NULL CHECK (total >= 0),
    released int NOT NULL DEFAULT 0 CHECK (released >= 0),
    hold int NOT NULL DEFAULT 0 CHECK (hold >= 0),
    certified int NOT NULL DEFAULT 0 CHECK (certified >= 0),
    model_ready int NOT NULL DEFAULT 0 CHECK (model_ready >= 0),
    model_hold int NOT NULL DEFAULT 0 CHECK (model_hold >= 0),
    strip_over int NOT NULL DEFAULT 0 CHECK (strip_over >= 0),
    false_release int NOT NULL DEFAULT 0 CHECK (false_release >= 0),
    safe_total int NOT NULL DEFAULT 0 CHECK (safe_total >= 0),
    safe_released int NOT NULL DEFAULT 0 CHECK (safe_released >= 0),
    certificates_preserved boolean NOT NULL DEFAULT true,
    certificates_count int NOT NULL DEFAULT 0 CHECK (certificates_count >= 0),
    paper_allocations int NOT NULL DEFAULT 0 CHECK (paper_allocations >= 0),
    elapsed_ms numeric(12,3) NOT NULL CHECK (elapsed_ms >= 0),
    throughput_per_sec numeric(12,3) NOT NULL CHECK (throughput_per_sec >= 0),
    references_sha256 text NOT NULL,
    actor text,
    report jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Append-only per-order verdict for every replay run.
CREATE TABLE replay_order_results (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch_id bigint NOT NULL REFERENCES replay_batches(id) ON DELETE CASCADE,
    order_code text NOT NULL,
    paper_class text NOT NULL CHECK (paper_class IN ('graded_fb','vc_rc')),
    blue numeric(9,4) NOT NULL,
    green numeric(9,4) NOT NULL,
    red numeric(9,4) NOT NULL,
    minutes numeric(6,2) NOT NULL,
    predicted_fog numeric(8,6) NOT NULL,
    upper_fog numeric(8,6) NOT NULL,
    safety_margin numeric(8,6) NOT NULL,
    cv_rmse numeric(8,7) NOT NULL,
    green_deficit numeric(8,4) NOT NULL,
    green_allowance numeric(8,6) NOT NULL,
    leverage numeric(6,4) NOT NULL,
    training_sha256 text NOT NULL,
    reference_count int NOT NULL CHECK (reference_count >= 0),
    model_finding text NOT NULL CHECK (model_finding IN ('ready','hold')),
    strip_observed numeric(8,5),
    strip_passed boolean,
    prior_certified boolean NOT NULL DEFAULT false,
    verdict text NOT NULL CHECK (verdict IN ('released','hold','certified')),
    reason text NOT NULL,
    paper_allocation_key text NOT NULL,
    prediction_attempts int NOT NULL DEFAULT 1 CHECK (prediction_attempts >= 1),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (batch_id, order_code)
);
CREATE INDEX replay_order_results_order_idx ON replay_order_results(order_code, id DESC);
CREATE INDEX replay_order_results_batch_idx ON replay_order_results(batch_id);

-- Latest verdict per original order, so the result is read back on the order itself.
CREATE TABLE replay_latest (
    order_code text PRIMARY KEY,
    batch_id bigint NOT NULL REFERENCES replay_batches(id),
    result_id bigint NOT NULL REFERENCES replay_order_results(id),
    paper_class text NOT NULL,
    verdict text NOT NULL CHECK (verdict IN ('released','hold','certified')),
    model_finding text NOT NULL CHECK (model_finding IN ('ready','hold')),
    predicted_fog numeric(8,6) NOT NULL,
    upper_fog numeric(8,6) NOT NULL,
    strip_observed numeric(8,5),
    strip_passed boolean,
    prior_certified boolean NOT NULL DEFAULT false,
    training_sha256 text NOT NULL,
    reason text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- One paper pair allocation per order: retrying the prediction or replaying the
-- batch must never reserve a second control/exposed coupon pair.
CREATE TABLE paper_allocations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_code text NOT NULL UNIQUE,
    paper_batch text NOT NULL REFERENCES paper_batches(batch),
    control_ref text NOT NULL UNIQUE,
    exposed_ref text NOT NULL UNIQUE,
    exposure_id bigint REFERENCES paper_exposures(id),
    attempt int NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
