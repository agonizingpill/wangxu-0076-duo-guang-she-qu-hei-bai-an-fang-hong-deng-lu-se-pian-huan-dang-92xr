"""Estimate black-and-white paper fog with principal component regression.

The model lineage is unchanged: standardized integrated doses -> two principal
components -> ridge regression on measured fog.  The release decision now uses
the conservative cross-validated upper bound implemented in
:mod:`domain.fog_gate` so that low-green boundary orders are held instead of
producing a predicted-ready result that the witness strip then contradicts.
"""
from hashlib import sha256
import json

import numpy as np

from core.errors import DomainError
from domain.fog_gate import FOG_LIMIT, RULE_VERSION, FogCalibration


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


def doses(row):
    return [float(row[name] * row["minutes"]) for name in ("blue", "green", "red")]


def assess(history, reported):
    if len(history) < 24:
        raise DomainError(409, "Photometric calibration requires 24 prior checks in the same paper class")
    try:
        calibration = FogCalibration(reported.get("paper_class", "unknown"), history)
    except ValueError as exc:
        raise DomainError(409, str(exc)) from exc

    point = {name: reported[name] for name in ("blue", "green", "red", "minutes")}
    point_dose = np.asarray(doses(point), dtype=float)
    if np.any(point_dose < calibration.x_min) or np.any(point_dose > calibration.x_max):
        raise DomainError(409, "Integrated lamp readings exceed this paper class's calibration range")

    score = calibration.score_one(point)
    return {
        "method": "principal_component_regression",
        "rule_version": RULE_VERSION,
        "release_limit": FOG_LIMIT,
        "sample_count": len(history),
        "training_sha256": fingerprint(history),
        "explained_variance_ratio": calibration.explained_variance_ratio,
        "training_rmse": calibration.training_rmse,
        "cv_rmse": score.cv_rmse,
        "residual_q95": score.residual_q95,
        "predicted_fog": score.predicted_fog,
        "upper_fog": score.upper_fog,
        "safety_margin": score.safety_margin,
        "leverage": score.leverage,
        "green_deficit": score.green_deficit,
        "green_allowance": score.green_allowance,
        "finding": score.finding,
        "decision_reason": score.reason,
    }
