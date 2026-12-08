"""Conservative fog release gate with out-of-sample uncertainty.

The original rule released a trial when ``predicted_fog + training_rmse <= 0.05``.
Training RMSE is an in-sample residual and therefore optimistic, and the flat
margin does not cover the low-green edge cases where the green channel reads
low while the paper still develops excess fog.  The gate used by both the live
model job and the 500-order batch replay is:

``upper_fog = predicted + z * cv_rmse * (1 + leverage) + measure_buffer
             + green_deficit_allowance``

and a point is ``ready`` only when ``upper_fog <= FOG_LIMIT``.  The components
are deliberately additive and inspectable so replay results can explain why a
boundary order was held.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

FOG_LIMIT = 0.05
RULE_VERSION = "pcr-conservative-v2"

# One-sided ~95% normal multiplier for the cross-validated residual scale.
SAFETY_Z = 1.645
# Floor so a perfectly fitted synthetic class still carries a physical margin.
CV_RMSE_FLOOR = 0.0015
# Coupon / reference density measurement noise buffer (density units).
MEASURE_BUFFER = 0.0025
# Extra multiplier on the green-channel deficit allowance (coefficient + drift).
GREEN_DEFICIT_K = 1.4
# How strongly feature-space leverage widens the residual margin.
LEVERAGE_K = 0.5
LEVERAGE_CLIP = 2.0
# Number of cross-validation folds used for the honest residual scale.
CV_FOLDS = 5
MIN_REFERENCES = 24
MIN_RANK = 2


def doses(row) -> list[float]:
    """Integrated lamp dose per channel: reading * exposure minutes."""
    return [
        float(row["blue"]) * float(row["minutes"]),
        float(row["green"]) * float(row["minutes"]),
        float(row["red"]) * float(row["minutes"]),
    ]


@dataclass
class GateScore:
    predicted_fog: float
    upper_fog: float
    safety_margin: float
    cv_rmse: float
    training_rmse: float
    residual_q95: float
    leverage: float
    green_deficit: float
    green_allowance: float
    in_range: bool
    finding: str
    reason: str


class FogCalibration:
    """PCA + Ridge calibration for one paper class, fitted once and scored in bulk."""

    def __init__(self, paper_class: str, rows: list[dict]):
        self.paper_class = paper_class
        self.rows = rows
        self.sample_count = len(rows)
        if self.sample_count < MIN_REFERENCES:
            raise ValueError(f"{paper_class}: at least {MIN_REFERENCES} reference checks required")

        x = np.asarray([doses(row) for row in rows], dtype=float)
        y = np.asarray([float(row["measured_fog"]) for row in rows], dtype=float)
        self.x_min = x.min(axis=0)
        self.x_max = x.max(axis=0)

        self.scaler = StandardScaler().fit(x)
        standardized = self.scaler.transform(x)
        if np.linalg.matrix_rank(standardized) < MIN_RANK:
            raise ValueError(f"{paper_class}: calibration must vary in at least two directions")

        self.pca = PCA(n_components=MIN_RANK, svd_solver="full").fit(standardized)
        learned = self.pca.transform(standardized)
        self.fit = Ridge(alpha=0.25).fit(learned, y)
        in_sample = self.fit.predict(learned)
        self.training_rmse = float(np.sqrt(np.mean((in_sample - y) ** 2)))
        self.explained_variance_ratio = [
            round(float(v), 7) for v in self.pca.explained_variance_ratio_
        ]

        # Honest out-of-sample residual scale via folded refits of the whole pipeline.
        oos = np.zeros_like(y)
        folds = KFold(n_splits=min(CV_FOLDS, len(rows)), shuffle=True, random_state=76102)
        for train_idx, test_idx in folds.split(x):
            scaler = StandardScaler().fit(x[train_idx])
            pca = PCA(n_components=MIN_RANK, svd_solver="full").fit(scaler.transform(x[train_idx]))
            model = Ridge(alpha=0.25).fit(
                pca.transform(scaler.transform(x[train_idx])), y[train_idx]
            )
            oos[test_idx] = model.predict(pca.transform(scaler.transform(x[test_idx])))
        residuals = oos - y
        self.cv_rmse = max(float(np.sqrt(np.mean(residuals ** 2))), CV_RMSE_FLOOR)
        self.residual_q95 = float(np.quantile(np.abs(residuals), 0.95))

        # Direct dose->fog ridge gives an upper-side green coefficient used when a
        # reported green channel is anomalously low relative to blue.
        direct = Ridge(alpha=1.0).fit(x, y)
        self.green_dose_coef = float(direct.coef_[1])

        # Historical green-vs-blue relationship in channel units (minutes cancel
        # within a row but exposures differ, so fit on raw readings as recorded).
        blue = np.asarray([float(row["blue"]) for row in rows], dtype=float)
        green = np.asarray([float(row["green"]) for row in rows], dtype=float)
        self.green_slope, self.green_intercept = np.linalg.lstsq(
            np.vstack([blue, np.ones_like(blue)]).T, green, rcond=None
        )[0]
        self.green_slope = float(self.green_slope)
        self.green_intercept = float(self.green_intercept)

        # Mahalanobis-style leverage in standardized dose space.
        self.inv_cov = np.linalg.pinv(np.cov(standardized.T))
        distances = np.einsum("ij,jk,ik->i", standardized, self.inv_cov, standardized)
        self.distance_median = float(np.median(distances))
        self.distance_q90 = float(np.quantile(distances, 0.90))

    def score_many(self, points: list[dict]) -> list[GateScore]:
        if not points:
            return []
        x = np.asarray([doses(p) for p in points], dtype=float)
        standardized = self.scaler.transform(x)
        predicted = np.maximum(
            0.0, self.fit.predict(self.pca.transform(standardized))
        )

        distances = np.einsum("ij,jk,ik->i", standardized, self.inv_cov, standardized)
        span = max(self.distance_q90 - self.distance_median, 1e-9)
        leverage = np.clip((distances - self.distance_median) / span, 0.0, LEVERAGE_CLIP)

        blue = np.asarray([float(p["blue"]) for p in points], dtype=float)
        green = np.asarray([float(p["green"]) for p in points], dtype=float)
        minutes = np.asarray([float(p["minutes"]) for p in points], dtype=float)
        expected_green = self.green_slope * blue + self.green_intercept
        green_deficit = np.maximum(0.0, expected_green - green)
        green_allowance = green_deficit * minutes * self.green_dose_coef * GREEN_DEFICIT_K

        residual_margin = SAFETY_Z * self.cv_rmse * (1.0 + LEVERAGE_K * leverage)
        margin = residual_margin + MEASURE_BUFFER + green_allowance

        in_range = np.all(x >= self.x_min, axis=1) & np.all(x <= self.x_max, axis=1)

        scores: list[GateScore] = []
        for i, point in enumerate(points):
            upper = float(predicted[i] + margin[i])
            if not bool(in_range[i]):
                finding, reason = "hold", "Integrated lamp readings exceed this paper class calibration range"
            elif upper <= FOG_LIMIT:
                finding, reason = "ready", "Conservative upper fog bound stays at or below the release limit"
            else:
                finding = "hold"
                drivers = []
                if green_allowance[i] > 0.004:
                    drivers.append("low-green reading adds a sensor-drift safety allowance")
                if leverage[i] > 0.5:
                    drivers.append("high-leverage dose point widens prediction uncertainty")
                if residual_margin[i] + MEASURE_BUFFER > 0.008:
                    drivers.append("cross-validated residual margin covers boundary noise")
                reason = "Conservative upper fog bound %.5f exceeds %.2f (%s)" % (
                    upper, FOG_LIMIT, "; ".join(drivers) or "boundary proximity"
                )
            scores.append(
                GateScore(
                    predicted_fog=round(float(predicted[i]), 6),
                    upper_fog=round(upper, 6),
                    safety_margin=round(float(margin[i]), 6),
                    cv_rmse=round(self.cv_rmse, 7),
                    training_rmse=round(self.training_rmse, 7),
                    residual_q95=round(self.residual_q95, 7),
                    leverage=round(float(leverage[i]), 4),
                    green_deficit=round(float(green_deficit[i]), 4),
                    green_allowance=round(float(green_allowance[i]), 6),
                    in_range=bool(in_range[i]),
                    finding=finding,
                    reason=reason,
                )
            )
        return scores

    def score_one(self, point: dict) -> GateScore:
        return self.score_many([point])[0]


def calibrate_all(conn, references_by_class: dict[str, list[dict]]) -> dict[str, FogCalibration]:
    """Fit one calibration per paper class; classes with too few rows are skipped."""
    return {
        paper: FogCalibration(paper, rows)
        for paper, rows in references_by_class.items()
        if len(rows) >= MIN_REFERENCES
    }
