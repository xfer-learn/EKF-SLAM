"""
slam_runner.py  –  Run EKF-SLAM alongside the differential drive simulator.

Launches the same robot simulator defined in diff_drive_sim.py and runs
EKF-SLAM in parallel every frame.  The estimated robot pose and landmark map
are drawn as a semi-transparent overlay on the world view.

Controls (same as diff_drive_sim.py plus):
    S           – save the current map to  slam_map.png
    Q / Esc     – quit and auto-save the map

Map image (slam_map.png) shows:
    • Grey boxes    – true obstacle positions
    • Blue line     – true robot trajectory
    • Green line    – EKF-estimated robot trajectory
    • Magenta dots  – estimated landmark positions
    • Ellipses      – 3-sigma position uncertainty for each landmark

Requirements:
    pip install pygame numpy
"""

import math
import sys

import numpy as np
import pygame

# ── Import simulator internals ────────────────────────────────────────────────
from diff_drive_sim import (
    BG_COLOR, BLACK, BLUE, GREEN, LIGHT_GRAY, ORANGE, PURPLE, RED,
    WORLD_BG, PANEL_BG,
    WORLD_W, WORLD_H, SIDE_PANEL_W, WINDOW_W, WINDOW_H,
    FPS, DT,
    OBSTACLE_BUTTON_RECT, NOISE_BUTTON_RECT, ROBOT_RADIUS, LIDAR_RANGE,
    Robot,
    cast_lidar, drive_from_keyboard, generate_obstacles, resolve_collisions,
    draw_obstacles, draw_lidar_world, draw_panel, draw_robot,
    wrap_angle,
)
from ekf_slam import EKFSLAM, extract_landmarks

# ── Overlay colours ───────────────────────────────────────────────────────────
EST_ROBOT_COLOR  = (50, 200, 80)      # green  – estimated pose
EST_TRAIL_COLOR  = (50, 200, 80, 120) # green semi-transparent trail
TRUE_TRAIL_COLOR = (100, 140, 255, 90)# blue  semi-transparent trail
LANDMARK_COLOR   = (220, 50, 220)     # magenta – landmark dots
ELLIPSE_COLOR    = (220, 50, 220)     # magenta – uncertainty ellipses


# ── Drawing helpers ───────────────────────────────────────────────────────────

def draw_cov_ellipse(surface, cx, cy, cov2x2, color, n_sigma=3):
    """
    Draw an uncertainty ellipse defined by a 2×2 covariance matrix.

    The ellipse axes are the eigenvectors of ``cov2x2``; their lengths are
    ``n_sigma * sqrt(eigenvalue)``.  The ellipse is approximated by a 36-sided
    polygon.
    """
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(cov2x2)
    except np.linalg.LinAlgError:
        return

    eigenvalues = np.maximum(eigenvalues, 0.0)   # guard against tiny negatives
    a     = n_sigma * math.sqrt(eigenvalues[1])  # semi-major axis
    b     = n_sigma * math.sqrt(eigenvalues[0])  # semi-minor axis
    angle = math.atan2(eigenvectors[1, 1], eigenvectors[0, 1])

    pts = []
    for deg in range(0, 360, 10):
        t  = math.radians(deg)
        ex = a * math.cos(t)
        ey = b * math.sin(t)
        # Rotate by the eigenvector angle
        rx = ex * math.cos(angle) - ey * math.sin(angle)
        ry = ex * math.sin(angle) + ey * math.cos(angle)
        pts.append((int(cx + rx), int(cy + ry)))

    if len(pts) >= 3:
        pygame.draw.polygon(surface, color, pts, 1)


def draw_slam_overlay(surface, slam: EKFSLAM, trail_est, trail_true):
    """
    Draw the EKF-SLAM state on top of the world view.

    Uses a per-frame SRCALPHA surface so existing simulator graphics show
    through the semi-transparent trails.
    """
    overlay = pygame.Surface((WORLD_W, WORLD_H), pygame.SRCALPHA)

    # ── True robot trajectory (blue) ──
    if len(trail_true) > 1:
        pts = [(int(x), int(y)) for x, y in trail_true]
        pygame.draw.lines(overlay, TRUE_TRAIL_COLOR, False, pts, 1)

    # ── Estimated robot trajectory (green) ──
    if len(trail_est) > 1:
        pts = [(int(x), int(y)) for x, y in trail_est]
        pygame.draw.lines(overlay, EST_TRAIL_COLOR, False, pts, 2)

    surface.blit(overlay, (0, 0))

    # ── Estimated landmarks ──
    for i, (lx, ly) in enumerate(slam.landmarks):
        ix, iy = int(lx), int(ly)
        pygame.draw.circle(surface, LANDMARK_COLOR, (ix, iy), 4)
        cov = slam.landmark_cov(i)
        draw_cov_ellipse(surface, lx, ly, cov, ELLIPSE_COLOR)

    # ── Estimated robot pose (green circle + heading line) ──
    x, y, theta = slam.robot_pose
    ix, iy = int(x), int(y)
    pygame.draw.circle(surface, EST_ROBOT_COLOR, (ix, iy), ROBOT_RADIUS, 2)
    ex = x + ROBOT_RADIUS * math.cos(theta)
    ey = y + ROBOT_RADIUS * math.sin(theta)
    pygame.draw.line(surface, EST_ROBOT_COLOR, (ix, iy), (int(ex), int(ey)), 2)


def draw_slam_legend(surface, slam: EKFSLAM):
    """Print a small legend / stats block in the bottom-left corner."""
    font = pygame.font.SysFont(None, 22)

    x, y, theta = slam.robot_pose
    lines = [
        f"EKF-SLAM  |  landmarks: {slam.n_landmarks}",
        f"Est. pose   x={x:.0f}  y={y:.0f}  θ={math.degrees(theta):.1f}°",
        f"[S] save map    [Q/Esc] quit & save",
    ]
    colors = [LANDMARK_COLOR, EST_ROBOT_COLOR, LIGHT_GRAY]

    yy = WORLD_H - 18 - len(lines) * 20
    for line, color in zip(lines, colors):
        txt = font.render(line, True, color)
        surface.blit(txt, (12, yy))
        yy += 20


# ── Map image export ──────────────────────────────────────────────────────────

def save_map(slam: EKFSLAM, trail_true, trail_est,
             obstacles, filename: str = "slam_map.png"):
    """
    Render and save the SLAM map as a PNG image.

    The image contains the ground-truth obstacle layout, both robot
    trajectories, estimated landmark positions, and 3-sigma uncertainty
    ellipses.
    """
    surf = pygame.Surface((WORLD_W, WORLD_H))
    surf.fill((250, 250, 252))

    # World border
    pygame.draw.rect(surf, BLACK, pygame.Rect(0, 0, WORLD_W, WORLD_H), 2)

    # Ground-truth obstacles (light grey)
    for r in obstacles:
        pygame.draw.rect(surf, (180, 180, 180), r)
        pygame.draw.rect(surf, (100, 100, 100), r, 1)

    # True robot trajectory
    if len(trail_true) > 1:
        pts = [(int(x), int(y)) for x, y in trail_true]
        pygame.draw.lines(surf, (150, 180, 255), False, pts, 1)

    # Estimated robot trajectory
    if len(trail_est) > 1:
        pts = [(int(x), int(y)) for x, y in trail_est]
        pygame.draw.lines(surf, (50, 160, 60), False, pts, 2)

    # Estimated landmarks + uncertainty ellipses
    for i, (lx, ly) in enumerate(slam.landmarks):
        ix, iy = int(lx), int(ly)
        pygame.draw.circle(surf, LANDMARK_COLOR, (ix, iy), 5)
        cov = slam.landmark_cov(i)
        draw_cov_ellipse(surf, lx, ly, cov, LANDMARK_COLOR)

    # Final estimated pose
    x, y, theta = slam.robot_pose
    pygame.draw.circle(surf, (50, 200, 80), (int(x), int(y)), 10, 3)
    ex = x + 18 * math.cos(theta)
    ey = y + 18 * math.sin(theta)
    pygame.draw.line(surf, (50, 200, 80), (int(x), int(y)), (int(ex), int(ey)), 3)

    # Legend
    font_title = pygame.font.SysFont(None, 30)
    font_small = pygame.font.SysFont(None, 22)
    surf.blit(font_title.render("EKF-SLAM Map", True, BLACK), (12, 10))

    legend = [
        ((150, 180, 255), "True trajectory"),
        ((50,  160,  60), "Estimated trajectory"),
        (LANDMARK_COLOR,  "Landmarks (3σ ellipse)"),
        ((50,  200,  80), "Final estimated pose"),
    ]
    yy = 40
    for color, label in legend:
        pygame.draw.rect(surf, color, pygame.Rect(12, yy, 14, 14))
        surf.blit(font_small.render(label, True, BLACK), (32, yy))
        yy += 20

    pygame.image.save(surf, filename)
    print(f"[SLAM] Map saved → {filename}")


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("EKF-SLAM  ·  Differential Drive Simulator")
    clock = pygame.time.Clock()

    # ── Robot & world state ──
    start_x = WORLD_W * 0.35
    start_y = WORLD_H * 0.5
    robot = Robot(x=start_x, y=start_y, theta=0.0)

    obstacles_on    = False
    sensor_noise_on = False
    obstacles       = []

    # ── EKF-SLAM ──
    slam = EKFSLAM(init_x=start_x, init_y=start_y, init_theta=0.0)

    # Track cumulative encoder readings to compute per-frame deltas
    prev_left  = 0.0
    prev_right = 0.0

    # Trajectory histories (for visualisation and map export)
    trail_true = [(robot.x, robot.y)]
    trail_est  = [(start_x, start_y)]

    # Sub-sample trails so very long runs don't bog down pygame.draw.lines
    TRAIL_MAX  = 4000
    TRAIL_STEP = 2    # record every N-th frame

    frame_count = 0
    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0
        if dt <= 0:
            dt = DT

        mouse_pos = pygame.mouse.get_pos()

        # ── Events ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_map(slam, trail_true, trail_est, obstacles)
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    save_map(slam, trail_true, trail_est, obstacles)
                    running = False
                elif event.key == pygame.K_s:
                    save_map(slam, trail_true, trail_est, obstacles)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if OBSTACLE_BUTTON_RECT.collidepoint(event.pos):
                    obstacles_on = not obstacles_on
                    if obstacles_on:
                        obstacles = generate_obstacles(robot)
                    else:
                        obstacles = []
                elif NOISE_BUTTON_RECT.collidepoint(event.pos):
                    sensor_noise_on = not sensor_noise_on

        # ── Simulator step ──
        keys = pygame.key.get_pressed()
        drive_from_keyboard(robot, keys, dt)
        robot.update(dt, sensor_noise_on)

        if obstacles_on:
            resolve_collisions(robot, obstacles)

        hits_local, hits_world = cast_lidar(
            robot,
            obstacles if obstacles_on else [],
            sensor_noise_on,
        )

        # ── EKF-SLAM step ──
        # Motion update: use measured encoder deltas (noisy when noise is on)
        dl = robot.left_distance_meas  - prev_left
        dr = robot.right_distance_meas - prev_right
        prev_left  = robot.left_distance_meas
        prev_right = robot.right_distance_meas

        slam.predict(dl, dr)

        # Measurement update: extract corner landmarks from LiDAR scan.
        # hits_world is required so boundary hits can be filtered out.
        observations = extract_landmarks(hits_local, hits_world,
                                         LIDAR_RANGE, WORLD_W, WORLD_H)
        if observations:
            slam.update(observations)

        # ── Record trajectories ──
        frame_count += 1
        if frame_count % TRAIL_STEP == 0:
            trail_true.append((robot.x, robot.y))
            ex, ey, _ = slam.robot_pose
            trail_est.append((ex, ey))

            # Keep list lengths bounded
            if len(trail_true) > TRAIL_MAX:
                trail_true = trail_true[-TRAIL_MAX:]
                trail_est  = trail_est [-TRAIL_MAX:]

        # ── Render ──
        screen.fill(BG_COLOR)
        world_rect = pygame.Rect(0, 0, WORLD_W, WORLD_H)
        pygame.draw.rect(screen, WORLD_BG, world_rect)
        pygame.draw.rect(screen, BLACK, world_rect, 2)

        if obstacles_on:
            draw_obstacles(screen, obstacles)

        draw_lidar_world(screen, robot, hits_world)
        draw_robot(screen, robot)

        # SLAM overlay (landmarks, estimated pose, trajectories)
        draw_slam_overlay(screen, slam, trail_est, trail_true)
        draw_slam_legend(screen, slam)

        draw_panel(
            screen, robot, hits_local, clock,
            mouse_pos, obstacles_on, sensor_noise_on,
        )

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
