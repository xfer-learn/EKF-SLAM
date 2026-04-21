"""
ekf_slam.py  –  Extended Kalman Filter SLAM for a 2-D differential drive robot.

STATE VECTOR
------------
    mu = [ x,  y,  θ,  lx_0, ly_0,  lx_1, ly_1, ... ]
           ^^^robot^^^  ^^^^^^^^^^^landmarks^^^^^^^^^^^

    The state grows by 2 each time a new landmark is discovered.

MOTION MODEL  (predict step)
-----------------------------
    Inputs: left and right encoder deltas  dl, dr  (pixels)

    d       = (dl + dr) / 2          # arc length
    dθ      = (dr - dl) / L          # heading change,  L = wheel base
    θ_mid   = θ + dθ/2               # mid-point heading (better accuracy)

    x'  = x + d·cos(θ_mid)
    y'  = y + d·sin(θ_mid)
    θ'  = θ + dθ

MEASUREMENT MODEL  (update step)
----------------------------------
    Each landmark is observed as  z = [range, bearing]  in the robot frame.

    dx     = lx - x
    dy     = ly - y
    range  = √(dx² + dy²)
    bearing= atan2(dy, dx) - θ
"""

import math
import numpy as np

# ── Constants (must match diff_drive_sim.py) ──────────────────────────────────
WHEEL_BASE = 50.0        # pixels

# Process noise: inflate slightly above simulator's true encoder noise so the
# filter doesn't over-trust odometry.
ENCODER_NOISE_STD = 0.5  # pixels per step

# Measurement noise for range (px) and bearing (rad)
MEAS_RANGE_STD   = 4.0
MEAS_BEARING_STD = 0.05   # ≈ 3°

# Euclidean gate used for data association (pixels).
# An observation is matched to the nearest known landmark within this radius;
# farther observations initialise a new landmark.
ASSOC_GATE_PX = 40.0

# A LiDAR hit is treated as a corner candidate when the Euclidean gap to an
# adjacent scan point exceeds this value (pixels).
CORNER_GAP_PX = 20.0

# Reject hits that are too close (sensor blind spot) or at max range.
MIN_HIT_RANGE = 15.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def wrap_angle(a: float) -> float:
    """Wrap angle to [-π, π]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def extract_landmarks(hits_local: list, hits_world: list,
                      lidar_range: float,
                      world_w: float, world_h: float) -> list:
    """
    Extract corner landmarks from a LiDAR scan by detecting range
    discontinuities.

    A scan point is a corner candidate when the Euclidean gap to either
    its predecessor or successor in the scan exceeds CORNER_GAP_PX.  This
    reliably fires at the edges of rectangular obstacles.

    World-boundary hits are explicitly rejected: the simulator treats the
    boundary walls as obstacles, so without this filter the robot would
    "discover" spurious landmarks wherever its LiDAR rays intersect a wall.

    Parameters
    ----------
    hits_local  : list of (local_x, local_y, dist) – robot-frame output of
                  cast_lidar().
    hits_world  : list of (world_x, world_y, dist) – world-frame output of
                  cast_lidar() (same length, same order).
    lidar_range : maximum sensor range (used to filter max-range misses).
    world_w, world_h : world dimensions in pixels.

    Returns
    -------
    List of (range_px, bearing_rad) observations in the robot frame.
    """
    max_range    = lidar_range - 5.0   # 5 px margin filters exact-max hits
    WALL_MARGIN  = 8.0                 # px – discard hits this close to any wall
    n = len(hits_local)
    observations = []

    for i in range(n):
        lx, ly, d = hits_local[i]
        wx, wy, _ = hits_world[i]

        # Filter 1: max-range misses and blind-spot hits
        if d >= max_range or d < MIN_HIT_RANGE:
            continue

        # Filter 2: world boundary – the simulator returns boundary crossings
        # as hits, but they are not real obstacle landmarks.
        if (wx <= WALL_MARGIN or wx >= world_w - WALL_MARGIN or
                wy <= WALL_MARGIN or wy >= world_h - WALL_MARGIN):
            continue

        lx_prev, ly_prev, d_prev = hits_local[(i - 1) % n]
        lx_next, ly_next, d_next = hits_local[(i + 1) % n]
        wx_prev, wy_prev, _      = hits_world[(i - 1) % n]
        wx_next, wy_next, _      = hits_world[(i + 1) % n]

        # Treat adjacent boundary or max-range hits as "no obstacle" so that
        # the gap at the edge of an obstacle is always detected.
        prev_is_wall = (d_prev >= max_range or
                        wx_prev <= WALL_MARGIN or wx_prev >= world_w - WALL_MARGIN or
                        wy_prev <= WALL_MARGIN or wy_prev >= world_h - WALL_MARGIN)
        next_is_wall = (d_next >= max_range or
                        wx_next <= WALL_MARGIN or wx_next >= world_w - WALL_MARGIN or
                        wy_next <= WALL_MARGIN or wy_next >= world_h - WALL_MARGIN)

        if prev_is_wall:
            gap_before = CORNER_GAP_PX + 1
        else:
            gap_before = math.hypot(lx - lx_prev, ly - ly_prev)

        if next_is_wall:
            gap_after = CORNER_GAP_PX + 1
        else:
            gap_after = math.hypot(lx_next - lx, ly_next - ly)

        if gap_before > CORNER_GAP_PX or gap_after > CORNER_GAP_PX:
            observations.append((d, math.atan2(ly, lx)))

    return observations


# ── EKF-SLAM class ────────────────────────────────────────────────────────────

class EKFSLAM:
    """
    Full-state EKF-SLAM.

    The state mean ``mu`` and covariance ``Sigma`` grow dynamically as new
    landmarks are discovered.
    """

    def __init__(self, init_x: float, init_y: float, init_theta: float):
        """
        Initialise with a known starting pose (zero covariance on the robot).
        """
        self.mu    = np.array([init_x, init_y, init_theta], dtype=float)
        self.Sigma = np.zeros((3, 3), dtype=float)

        self.n_landmarks = 0

        # Measurement noise covariance  Q  (2×2 for [range, bearing])
        self.Q = np.diag([MEAS_RANGE_STD ** 2, MEAS_BEARING_STD ** 2])

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def n_states(self) -> int:
        """Total number of state variables  (3 + 2·n_landmarks)."""
        return 3 + 2 * self.n_landmarks

    @property
    def robot_pose(self) -> np.ndarray:
        """Copy of the estimated robot pose  [x, y, θ]."""
        return self.mu[:3].copy()

    @property
    def landmarks(self) -> list:
        """List of estimated landmark world positions  [(x, y), ...]."""
        return [(self.mu[3 + 2 * i], self.mu[4 + 2 * i])
                for i in range(self.n_landmarks)]

    def landmark_cov(self, i: int) -> np.ndarray:
        """Return the 2×2 position covariance matrix for landmark ``i``."""
        idx = 3 + 2 * i
        return self.Sigma[idx:idx + 2, idx:idx + 2].copy()

    # ── Predict step ──────────────────────────────────────────────────────────

    def predict(self, dl: float, dr: float):
        """
        EKF prediction step using differential drive kinematics.

        Parameters
        ----------
        dl, dr : left/right encoder-measured wheel travel this time step (px).
        """
        x, y, theta = self.mu[:3]
        n = self.n_states

        d         = 0.5 * (dl + dr)
        dtheta    = (dr - dl) / WHEEL_BASE
        theta_mid = theta + 0.5 * dtheta   # mid-point integration

        # ── Propagate state mean ──
        self.mu[0] = x + d * math.cos(theta_mid)
        self.mu[1] = y + d * math.sin(theta_mid)
        self.mu[2] = wrap_angle(theta + dtheta)

        # ── Jacobian of new pose w.r.t. old pose  Gx (3×3) ──
        Gx = np.array([
            [1.0, 0.0, -d * math.sin(theta_mid)],
            [0.0, 1.0,  d * math.cos(theta_mid)],
            [0.0, 0.0,  1.0],
        ])

        # ── Jacobian of new pose w.r.t. encoder inputs [dl, dr]  Gu (3×2) ──
        # Each column is ∂(new_pose)/∂dl and ∂(new_pose)/∂dr respectively.
        # The cross terms arise because θ_mid depends on (dr-dl).
        s, c   = math.sin(theta_mid), math.cos(theta_mid)
        inv2L  = 0.5 / WHEEL_BASE
        Gu = np.array([
            [0.5 * c + d * (-s) * (-inv2L),  0.5 * c + d * (-s) * inv2L],
            [0.5 * s + d *  c  * (-inv2L),   0.5 * s + d *  c  * inv2L],
            [-1.0 / WHEEL_BASE,               1.0 / WHEEL_BASE],
        ])

        # Process noise projected into pose space  R = Gu · M · Guᵀ
        M = np.diag([ENCODER_NOISE_STD ** 2, ENCODER_NOISE_STD ** 2])
        R = Gu @ M @ Gu.T   # 3×3

        # Full Jacobian over the entire state (identity block for landmarks)
        G = np.eye(n)
        G[:3, :3] = Gx

        # Covariance prediction:  Σ = G Σ Gᵀ + [R 0; 0 0]
        self.Sigma          = G @ self.Sigma @ G.T
        self.Sigma[:3, :3] += R

    # ── Update step ───────────────────────────────────────────────────────────

    def update(self, observations: list):
        """
        EKF update step for all landmark observations from one LiDAR scan.

        For each observation:
          1. Convert to world frame and find the nearest known landmark.
          2. If outside the association gate → initialise a new landmark.
          3. Otherwise → apply an EKF correction.

        Parameters
        ----------
        observations : list of (range_px, bearing_rad) in the robot frame,
                       typically from ``extract_landmarks()``.
        """
        x, y, theta = self.mu[:3]

        for r_obs, b_obs in observations:
            # Predicted world position of this observation
            lx_obs = x + r_obs * math.cos(theta + b_obs)
            ly_obs = y + r_obs * math.sin(theta + b_obs)

            # ── Data association: nearest neighbour ──
            best_idx  = -1
            best_dist = float('inf')

            for i in range(self.n_landmarks):
                ed = math.hypot(lx_obs - self.mu[3 + 2 * i],
                                ly_obs - self.mu[4 + 2 * i])
                if ed < best_dist:
                    best_dist = ed
                    best_idx  = i

            # ── Initialise new landmark ──
            if best_idx == -1 or best_dist > ASSOC_GATE_PX:
                n = self.n_states

                new_mu        = np.zeros(n + 2)
                new_mu[:n]    = self.mu
                new_mu[n]     = lx_obs
                new_mu[n + 1] = ly_obs
                self.mu       = new_mu

                new_Sigma              = np.zeros((n + 2, n + 2))
                new_Sigma[:n, :n]      = self.Sigma
                new_Sigma[n,     n]    = 500.0   # large initial uncertainty (px²)
                new_Sigma[n + 1, n + 1]= 500.0
                self.Sigma             = new_Sigma

                self.n_landmarks += 1
                best_idx = self.n_landmarks - 1

            # ── Apply EKF correction ──
            self._correct(best_idx, r_obs, b_obs)

        # Keep heading wrapped after all corrections
        self.mu[2] = wrap_angle(self.mu[2])

    # ── Internal correction ───────────────────────────────────────────────────

    def _correct(self, lm_idx: int, r_obs: float, b_obs: float):
        """
        One EKF measurement update for a single (observation ↔ landmark) pair.

        The measurement Jacobian H maps the full state to the predicted
        [range, bearing] observation so the Kalman gain can correct every
        element of the state – robot pose and all landmarks simultaneously.
        """
        x, y, theta = self.mu[:3]
        n  = self.n_states
        li = 3 + 2 * lm_idx    # column index of this landmark's x in mu

        dx = self.mu[li]     - x
        dy = self.mu[li + 1] - y
        q  = dx * dx + dy * dy
        sq = math.sqrt(q)

        # Predicted measurement
        r_pred = sq
        b_pred = wrap_angle(math.atan2(dy, dx) - theta)

        # Innovation  (wrap bearing difference to avoid ±π jumps)
        innov = np.array([r_obs - r_pred,
                          wrap_angle(b_obs - b_pred)])

        # ── Measurement Jacobian  H  (2 × n) ──
        H = np.zeros((2, n))

        # Columns for robot pose (0, 1, 2)
        H[0, 0] = -dx / sq;   H[0, 1] = -dy / sq;   H[0, 2] =  0.0
        H[1, 0] =  dy / q;    H[1, 1] = -dx / q;    H[1, 2] = -1.0

        # Columns for the matched landmark (li, li+1)
        H[0, li]     =  dx / sq;   H[0, li + 1] =  dy / sq
        H[1, li]     = -dy / q;    H[1, li + 1] =  dx / q

        # Innovation covariance  S = H Σ Hᵀ + Q
        S = H @ self.Sigma @ H.T + self.Q

        # Kalman gain  K = Σ Hᵀ S⁻¹
        K = self.Sigma @ H.T @ np.linalg.inv(S)

        # State update
        self.mu = self.mu + K @ innov

        # Covariance update – Joseph form for numerical stability:
        #   Σ = (I - KH) Σ (I - KH)ᵀ + K Q Kᵀ
        IKH        = np.eye(n) - K @ H
        self.Sigma = IKH @ self.Sigma @ IKH.T + K @ self.Q @ K.T
