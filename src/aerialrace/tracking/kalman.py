"""Constant-velocity Kalman filter with Mahalanobis gating, and the RTS smoother (proposal 5.5).

State s = [x, y, vx, vy] in reference-frame units; A and C as in proposal Eq. 4; Q is continuous
white acceleration of intensity q; the time step comes from the frame timestamps. Measurements
may be missing (NaN): the filter then predicts. Gaps longer than ``max_gap_s``, repeated gate
rejections and caller-given ``breaks`` (frames whose registration is invalid, proposal 5.3 step
5) end the current segment; the trajectory is split there instead of bridged, and each segment
is smoothed separately.

Local reference (``steps``): the state may instead live in each frame's own coordinates. Before
predicting frame k, the state of frame k-1 is re-based into frame k through the homography
H_{k<-k-1}: position p -> H p, velocity v -> J v and P -> T P T^T, with J the Jacobian of H at p
and T = diag(J, J). The transition is then F = A T (stored for the smoother). A frame without a
sound step ends the segment, since its coordinates cannot be related to the previous frame's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aerialrace.registration.homography import apply, jacobian

C = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

# per-frame status codes
NONE, INIT, MEASURED, PREDICTED, GATED = 0, 1, 2, 3, 4
STATUS_NAMES = {
    NONE: "none",
    INIT: "init",
    MEASURED: "measured",
    PREDICTED: "predicted",
    GATED: "gated",
}


@dataclass
class KalmanParams:
    q: float  # white-acceleration intensity, units^2 / s^3
    r: float  # measurement variance, units^2
    gate_chi2: float = 9.21
    max_consecutive_rejects: int = 3
    max_gap_s: float = 1.0
    init_speed_std: float = 300.0


def cv_model(dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    A = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    a, b, c = dt**3 / 3, dt**2 / 2, dt
    Q = q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
    return A, Q


@dataclass
class FilterResult:
    t: np.ndarray
    x: np.ndarray  # (n, 4) filtered state, NaN outside segments
    P: np.ndarray  # (n, 4, 4)
    x_pred: np.ndarray  # (n, 4) one-step prediction (for the smoother)
    P_pred: np.ndarray
    status: np.ndarray  # (n,) status codes
    segment: np.ndarray  # (n,) segment id, -1 outside
    F: np.ndarray | None = None  # (n, 4, 4) transition into frame k (local reference only)

    @property
    def valid(self) -> np.ndarray:
        """Frames with an estimate backed by a recent measurement (not prediction-only)."""
        return np.isin(self.status, (INIT, MEASURED))


def kalman_filter(
    t: np.ndarray,
    z: np.ndarray,
    p: KalmanParams,
    steps: np.ndarray | None = None,
    breaks: np.ndarray | None = None,
    cuts: np.ndarray | None = None,
) -> FilterResult:
    """``steps`` (n, 3, 3): H_{k<-k-1} per frame (NaN = no sound step), for a state in each
    frame's own coordinates (see the module docstring); None = one fixed reference frame.
    ``breaks`` (n,) bool: the segment ends before each True frame and the next measurement starts
    a new one (from the last velocity in a fixed reference); None = no breaks.
    ``cuts`` (n,) bool: a break after which nothing carries over, not even the velocity (a cut
    between two shots, or a frame outside every shot, task A-2); None = no cuts."""
    n = len(t)
    x_out, x_pred = np.full((n, 4), np.nan), np.full((n, 4), np.nan)
    P_out, P_pred = np.full((n, 4, 4), np.nan), np.full((n, 4, 4), np.nan)
    F_out = None if steps is None else np.full((n, 4, 4), np.nan)
    status, segment = np.zeros(n, int), np.full(n, -1)
    R = p.r * np.eye(2)
    seg, active, rejects, last_meas, x, P = -1, False, 0, -np.inf, None, None
    v_hint = np.zeros(2)

    def start(k: int, velocity: np.ndarray) -> None:
        nonlocal seg, active, rejects, last_meas, x, P
        seg += 1
        active, rejects, last_meas = True, 0, t[k]
        x = np.r_[z[k], velocity]
        P = np.diag([p.r, p.r, p.init_speed_std**2, p.init_speed_std**2])
        x_out[k], P_out[k], status[k], segment[k] = x, P, INIT, seg

    for k in range(n):
        has = bool(np.all(np.isfinite(z[k])))
        if active and steps is not None and not np.all(np.isfinite(steps[k])):
            _end_segment(k, status, segment, x_out, last_meas, t)  # frame k cannot be related
            active, v_hint = False, np.zeros(2)
        if active and breaks is not None and breaks[k]:
            _end_segment(k, status, segment, x_out, last_meas, t)  # do not bridge across frame k
            active = False
            if steps is not None:  # a local state's velocity is in the previous frame's axes
                v_hint = np.zeros(2)
        if cuts is not None and cuts[k]:  # another shot: no state, no velocity carries over
            if active:
                _end_segment(k, status, segment, x_out, last_meas, t)
            active, v_hint = False, np.zeros(2)
        if not active:
            if has:
                start(k, v_hint)
            continue
        A, Q = cv_model(t[k] - t[k - 1], p.q)
        if steps is not None:
            x, P, T = rebase(steps[k], x, P)
            F_out[k] = A @ T
        x, P = A @ x, A @ P @ A.T + Q
        x_pred[k], P_pred[k] = x, P
        st = PREDICTED
        if has:
            y = z[k] - C @ x
            S = C @ P @ C.T + R
            d2 = float(y @ np.linalg.solve(S, y))
            if d2 <= p.gate_chi2:
                K = P @ C.T @ np.linalg.inv(S)
                x = x + K @ y
                IKC = np.eye(4) - K @ C
                P = IKC @ P @ IKC.T + K @ R @ K.T  # Joseph form
                st, rejects, last_meas = MEASURED, 0, t[k]
            else:
                rejects += 1
                st = GATED
                if rejects >= p.max_consecutive_rejects:  # the model lost the car: restart here
                    _end_segment(k, status, segment, x_out, last_meas, t)
                    start(k, x[2:])
                    continue
        if t[k] - last_meas > p.max_gap_s:  # frame k is not stored: trim back from k - 1
            _end_segment(k, status, segment, x_out, last_meas, t)
            # a local state's velocity is in frame k's axes; the next segment's frame differs
            active, v_hint = False, x[2:] if steps is None else np.zeros(2)
            continue
        x_out[k], P_out[k], status[k], segment[k] = x, P, st, seg
        v_hint = x[2:]
    if active:
        _end_segment(n, status, segment, x_out, last_meas, t)
    return FilterResult(t, x_out, P_out, x_pred, P_pred, status, segment, F_out)


def rebase(H: np.ndarray, x: np.ndarray, P: np.ndarray):
    """State [p, v] and covariance of frame k-1 in frame k's coordinates (H = H_{k<-k-1}),
    linearised at p; returns (x, P, T) with T the 4x4 Jacobian of the map."""
    J = jacobian(H, x[:2])
    T = np.zeros((4, 4))
    T[:2, :2] = T[2:, 2:] = J
    x_new = np.r_[apply(H, x[:2])[0], J @ x[2:]]
    return x_new, T @ P @ T.T, T


def innovation_nis(f: FilterResult, z: np.ndarray, r: float) -> np.ndarray:
    """Normalised innovation squared d^2 of each measurement against the one-step prediction.

    The statistic the gate compares with ``gate_chi2`` (chi-square, 2 dof, if the model holds);
    NaN where there is no measurement or no prediction (first frame of a segment).
    """
    out = np.full(len(f.t), np.nan)
    R = r * np.eye(2)
    for k in np.flatnonzero(np.all(np.isfinite(z), axis=1) & np.isfinite(f.x_pred[:, 0])):
        y = z[k] - C @ f.x_pred[k]
        out[k] = float(y @ np.linalg.solve(C @ f.P_pred[k] @ C.T + R, y))
    return out


def _end_segment(stop: int, status, segment, x_out, last_meas: float, t) -> None:
    """Drop the prediction-only tail of the segment that ends before index ``stop``."""
    k = stop - 1
    while k >= 0 and segment[k] >= 0 and t[k] > last_meas and status[k] in (PREDICTED, GATED):
        x_out[k], status[k], segment[k] = np.nan, NONE, -1
        k -= 1


def rts_smooth(f: FilterResult, q: float) -> np.ndarray:
    """Rauch-Tung-Striebel smoother, run backwards over each segment; returns (n, 4).

    With a local reference each smoothed state stays in its own frame's coordinates."""
    xs = np.full_like(f.x, np.nan)
    for seg in np.unique(f.segment[f.segment >= 0]):
        idx = np.flatnonzero(f.segment == seg)
        xs[idx[-1]] = f.x[idx[-1]]
        Ps = f.P[idx[-1]]
        for j in range(len(idx) - 2, -1, -1):
            k, k1 = idx[j], idx[j + 1]
            A = cv_model(f.t[k1] - f.t[k], q)[0] if f.F is None else f.F[k1]
            G = f.P[k] @ A.T @ np.linalg.inv(f.P_pred[k1])
            xs[k] = f.x[k] + G @ (xs[k1] - f.x_pred[k1])
            Ps = f.P[k] + G @ (Ps - f.P_pred[k1]) @ G.T
    return xs
