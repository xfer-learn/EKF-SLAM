# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

```bash
pip install pygame numpy
```

| Command | What it does |
|---|---|
| `python diff_drive_sim.py` | Standalone simulator (no SLAM) |
| `python slam_runner.py` | Simulator + EKF-SLAM overlay |

**In `slam_runner.py`:** `S` saves the map now; `Q` / `Esc` quits and auto-saves `slam_map.png`.

## Architecture

Single-file simulator (`diff_drive_sim.py`, ~608 lines) implementing a differential-drive robot with sensor simulation for EKF-SLAM development.

### Core Classes

- **`Robot` (dataclass, ~line 97)**: Robot state (x, y, theta, wheel velocities) and all sensor simulation. Key methods:
  - `update()`: Integrates differential-drive kinematics, updates encoders and IMU each tick
  - Encoders output left/right cumulative distances + tick counts
  - IMU outputs body-frame acceleration (ax, ay) and gyro_z
- **`cast_lidar()` (~line 228)**: Raycasting engine — fires 72 rays at 5° increments, detects obstacle AABBs and world boundaries

### Simulation Loop

1. Keyboard input → `drive_from_keyboard()` adjusts wheel velocities with smooth ramping/damping
2. `Robot.update()` integrates physics and computes all sensor readings
3. `cast_lidar()` produces a LiDAR point cloud in world frame
4. `draw_*()` renders: left panel = 2D world view (robot + obstacles + LiDAR rays), right panel = sensor readouts + robot-centric point cloud

### Sensor Noise Model

All noise is toggleable at runtime via mouse clicks on the UI buttons:
- **Encoder noise**: Gaussian, σ=0.15 px/step (default off)
- **LiDAR noise**: Gaussian, σ=2.0 px (default off)
- **IMU noise**: Always on — σ=5.0 px/s² accelerometer, σ=0.03 rad/s gyro

### Key Constants (top of file, ~lines 1–90)

- World: 900×700 px, side panel: 360 px wide
- Wheel base: 50 px, max speed: 180 px/s, acceleration: 240 px/s²
- LiDAR: 72 rays, 220 px max range, 4 px step size
- Up to 8 randomly generated rectangular obstacles (50–120 px)

## EKF-SLAM Files

| File | Role |
|---|---|
| `ekf_slam.py` | Pure EKF-SLAM math — no pygame dependency |
| `slam_runner.py` | Game loop + SLAM integration + map export |

### `ekf_slam.py`

**`EKFSLAM` class** — full-state EKF: state vector grows as `[x, y, θ, lx₀, ly₀, lx₁, ly₁, …]`.
- `predict(dl, dr)` — differential drive motion model; propagates covariance via encoder noise Jacobian
- `update(observations)` — nearest-neighbour data association, new landmark initialisation, and per-landmark EKF correction using the Joseph-form covariance update
- `landmark_cov(i)` — returns 2×2 covariance for landmark `i` (used to draw uncertainty ellipses)

**`extract_landmarks(hits_local, lidar_range)`** — detects corner landmarks from the 72-ray LiDAR scan by finding range discontinuities (gap > 20 px between adjacent scan points). Returns `[(range, bearing), …]` observations in the robot frame.

### `slam_runner.py`

Imports all simulator functions from `diff_drive_sim.py` and implements its own game loop. Each frame:
1. `slam.predict(dl, dr)` with measured encoder deltas
2. `extract_landmarks()` on `hits_local`
3. `slam.update(observations)`
4. Overlay: green estimated pose, magenta landmark dots + 3σ ellipses, semi-transparent trajectories

`save_map()` renders a clean PNG with obstacles, both trajectories, landmarks, and uncertainty ellipses.
