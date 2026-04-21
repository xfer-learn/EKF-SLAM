import math
import random
import sys
from dataclasses import dataclass

import pygame

# ============================================================
# Differential Drive Robot Simulator with LiDAR, IMU, Encoders
# + Toggleable measurement noise for LiDAR and wheel encoders
# ============================================================
#
# Controls:
#   UP / DOWN    -> increase / decrease forward speed
#   LEFT / RIGHT -> turn left / right
#   SPACE        -> stop robot
#   Mouse click  -> click buttons in right panel
#
# Buttons:
#   Toggle Obstacles
#   Sensor Noise ON/OFF
#
# Requires:
#   pip install pygame
# ============================================================


# -----------------------------
# Configuration
# -----------------------------
WORLD_W = 900
WORLD_H = 700
SIDE_PANEL_W = 360
WINDOW_W = WORLD_W + SIDE_PANEL_W
WINDOW_H = WORLD_H

FPS = 60
DT = 1.0 / FPS

BG_COLOR = (245, 245, 245)
WORLD_BG = (250, 250, 252)
PANEL_BG = (220, 225, 235)

BLACK = (20, 20, 20)
GRAY = (130, 130, 130)
LIGHT_GRAY = (200, 200, 200)
RED = (220, 60, 60)
GREEN = (50, 160, 90)
BLUE = (70, 110, 220)
ORANGE = (230, 140, 40)
PURPLE = (140, 70, 190)
CYAN = (30, 160, 180)

ROBOT_COLOR = (70, 120, 230)
WHEEL_COLOR = (50, 50, 50)
OBSTACLE_COLOR = (110, 110, 110)
LIDAR_POINT_COLOR = (230, 70, 70)
BUTTON_COLOR = (30, 100, 220)
BUTTON_HOVER = (70, 150, 255)
BUTTON_TEXT = (255, 255, 255)

# Robot parameters
ROBOT_RADIUS = 22
WHEEL_BASE = 50.0          # pixels
WHEEL_RADIUS = 8.0         # pixels
MAX_WHEEL_SPEED = 180.0    # pixels/sec
WHEEL_ACCEL = 240.0        # pixels/sec^2
TURN_SPEED_DELTA = 120.0   # how strongly left/right adjust wheels

# Encoder parameters
ENCODER_TICKS_PER_REV = 360

# IMU parameters (always slightly noisy here)
IMU_NOISE_STD_ACCEL = 5.0
IMU_NOISE_STD_GYRO = 0.03

# Toggleable sensor noise parameters
ENCODER_DISTANCE_NOISE_STD = 0.15   # pixels per update
LIDAR_DISTANCE_NOISE_STD = 2.0      # pixels

# LiDAR parameters
LIDAR_RANGE = 220.0
LIDAR_NUM_RAYS = 72
LIDAR_STEP = 4.0

# Obstacle parameters
NUM_OBSTACLES = 8
OBSTACLE_MIN_SIZE = 50
OBSTACLE_MAX_SIZE = 120

# UI
OBSTACLE_BUTTON_RECT = pygame.Rect(WORLD_W + 20, 20, 220, 50)
NOISE_BUTTON_RECT = pygame.Rect(WORLD_W + 20, 85, 220, 50)
POINTCLOUD_RECT = pygame.Rect(WORLD_W + 20, 360, 300, 300)


@dataclass
class Robot:
    x: float
    y: float
    theta: float
    v_l: float = 0.0
    v_r: float = 0.0

    # Previous state for IMU approximation
    prev_v: float = 0.0
    prev_omega: float = 0.0

    # True encoder-integrated distances
    left_distance_true: float = 0.0
    right_distance_true: float = 0.0

    # Measured encoder-integrated distances
    left_distance_meas: float = 0.0
    right_distance_meas: float = 0.0

    # Displayed encoder ticks
    left_ticks: int = 0
    right_ticks: int = 0

    # IMU readings
    imu_ax_body: float = 0.0
    imu_ay_body: float = 0.0
    imu_gyro_z: float = 0.0

    def update(self, dt: float, sensor_noise_on: bool):
        # Differential-drive forward kinematics
        v = 0.5 * (self.v_r + self.v_l)
        omega = (self.v_r - self.v_l) / WHEEL_BASE

        # Approximate body-frame acceleration from change in forward speed
        ax_body = (v - self.prev_v) / dt
        ay_body = v * omega  # lateral acceleration approx in body frame

        # Update pose
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta += omega * dt
        self.theta = wrap_angle(self.theta)

        # Keep inside world bounds
        margin = ROBOT_RADIUS + 2
        self.x = max(margin, min(WORLD_W - margin, self.x))
        self.y = max(margin, min(WORLD_H - margin, self.y))

        # True wheel travel this step
        dl_true = self.v_l * dt
        dr_true = self.v_r * dt

        self.left_distance_true += dl_true
        self.right_distance_true += dr_true

        # Measured wheel travel this step
        dl_meas = dl_true
        dr_meas = dr_true

        if sensor_noise_on:
            dl_meas += random.gauss(0.0, ENCODER_DISTANCE_NOISE_STD)
            dr_meas += random.gauss(0.0, ENCODER_DISTANCE_NOISE_STD)

        self.left_distance_meas += dl_meas
        self.right_distance_meas += dr_meas

        wheel_circumference = 2.0 * math.pi * WHEEL_RADIUS
        self.left_ticks = int((self.left_distance_meas / wheel_circumference) * ENCODER_TICKS_PER_REV)
        self.right_ticks = int((self.right_distance_meas / wheel_circumference) * ENCODER_TICKS_PER_REV)

        # IMU readings with small noise
        self.imu_ax_body = ax_body + random.gauss(0.0, IMU_NOISE_STD_ACCEL)
        self.imu_ay_body = ay_body + random.gauss(0.0, IMU_NOISE_STD_ACCEL)
        self.imu_gyro_z = omega + random.gauss(0.0, IMU_NOISE_STD_GYRO)

        self.prev_v = v
        self.prev_omega = omega

    @property
    def v(self):
        return 0.5 * (self.v_r + self.v_l)

    @property
    def omega(self):
        return (self.v_r - self.v_l) / WHEEL_BASE


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def point_in_rects(x, y, rects):
    for r in rects:
        if r.collidepoint(x, y):
            return True
    return False


def generate_obstacles(robot: Robot):
    obstacles = []
    attempts = 0
    while len(obstacles) < NUM_OBSTACLES and attempts < 500:
        attempts += 1
        w = random.randint(OBSTACLE_MIN_SIZE, OBSTACLE_MAX_SIZE)
        h = random.randint(OBSTACLE_MIN_SIZE, OBSTACLE_MAX_SIZE)
        x = random.randint(30, WORLD_W - w - 30)
        y = random.randint(30, WORLD_H - h - 30)
        rect = pygame.Rect(x, y, w, h)

        if rect.inflate(120, 120).collidepoint(robot.x, robot.y):
            continue

        overlap = False
        for other in obstacles:
            if rect.colliderect(other.inflate(20, 20)):
                overlap = True
                break
        if not overlap:
            obstacles.append(rect)
    return obstacles


def cast_lidar(robot: Robot, obstacles, sensor_noise_on: bool):
    """Return list of LiDAR hits in robot-local and world coordinates."""
    hits_local = []
    hits_world = []

    for i in range(LIDAR_NUM_RAYS):
        a = robot.theta + (2 * math.pi * i / LIDAR_NUM_RAYS)
        hit = None

        d = 0.0
        while d <= LIDAR_RANGE:
            px = robot.x + d * math.cos(a)
            py = robot.y + d * math.sin(a)

            # World boundary as obstacle
            if px < 0 or px >= WORLD_W or py < 0 or py >= WORLD_H:
                hit = (px, py, d)
                break

            if point_in_rects(px, py, obstacles):
                hit = (px, py, d)
                break

            d += LIDAR_STEP

        if hit is None:
            px = robot.x + LIDAR_RANGE * math.cos(a)
            py = robot.y + LIDAR_RANGE * math.sin(a)
            hit = (px, py, LIDAR_RANGE)

        hx, hy, dist = hit

        # Add small distance noise if enabled
        measured_dist = dist
        if sensor_noise_on:
            measured_dist += random.gauss(0.0, LIDAR_DISTANCE_NOISE_STD)
            measured_dist = max(0.0, min(LIDAR_RANGE, measured_dist))

            hx = robot.x + measured_dist * math.cos(a)
            hy = robot.y + measured_dist * math.sin(a)

        dx = hx - robot.x
        dy = hy - robot.y

        # Robot-local coordinates
        local_x = math.cos(-robot.theta) * dx - math.sin(-robot.theta) * dy
        local_y = math.sin(-robot.theta) * dx + math.cos(-robot.theta) * dy

        hits_local.append((local_x, local_y, measured_dist))
        hits_world.append((hx, hy, measured_dist))

    return hits_local, hits_world


def drive_from_keyboard(robot: Robot, keys, dt):
    accel = 0.0
    turn = 0.0

    if keys[pygame.K_UP]:
        accel += WHEEL_ACCEL * dt
    if keys[pygame.K_DOWN]:
        accel -= WHEEL_ACCEL * dt
    if keys[pygame.K_LEFT]:
        turn -= TURN_SPEED_DELTA * dt
    if keys[pygame.K_RIGHT]:
        turn += TURN_SPEED_DELTA * dt

    robot.v_l += accel
    robot.v_r += accel

    robot.v_l -= turn
    robot.v_r += turn

    if not (keys[pygame.K_UP] or keys[pygame.K_DOWN]):
        robot.v_l *= 0.992
        robot.v_r *= 0.992

    if not (keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]):
        robot.v_l *= 0.998
        robot.v_r *= 0.998

    if keys[pygame.K_SPACE]:
        robot.v_l *= 0.85
        robot.v_r *= 0.85
        if abs(robot.v_l) < 1.0:
            robot.v_l = 0.0
        if abs(robot.v_r) < 1.0:
            robot.v_r = 0.0

    robot.v_l = clamp(robot.v_l, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)
    robot.v_r = clamp(robot.v_r, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)


def draw_robot(surface, robot: Robot):
    pygame.draw.circle(surface, ROBOT_COLOR, (int(robot.x), int(robot.y)), ROBOT_RADIUS)
    pygame.draw.circle(surface, BLACK, (int(robot.x), int(robot.y)), ROBOT_RADIUS, 2)

    hx = robot.x + ROBOT_RADIUS * math.cos(robot.theta)
    hy = robot.y + ROBOT_RADIUS * math.sin(robot.theta)
    pygame.draw.line(surface, BLACK, (robot.x, robot.y), (hx, hy), 3)

    left_wheel_center = (
        robot.x + (WHEEL_BASE / 2) * math.sin(robot.theta),
        robot.y - (WHEEL_BASE / 2) * math.cos(robot.theta),
    )
    right_wheel_center = (
        robot.x - (WHEEL_BASE / 2) * math.sin(robot.theta),
        robot.y + (WHEEL_BASE / 2) * math.cos(robot.theta),
    )

    draw_wheel(surface, left_wheel_center, robot.theta)
    draw_wheel(surface, right_wheel_center, robot.theta)


def draw_wheel(surface, center, theta):
    wheel_len = 18
    wheel_wid = 8
    cx, cy = center

    dx = math.cos(theta + math.pi / 2) * wheel_len / 2
    dy = math.sin(theta + math.pi / 2) * wheel_len / 2
    ex = math.cos(theta) * wheel_wid / 2
    ey = math.sin(theta) * wheel_wid / 2

    pts = [
        (cx - dx - ex, cy - dy - ey),
        (cx + dx - ex, cy + dy - ey),
        (cx + dx + ex, cy + dy + ey),
        (cx - dx + ex, cy - dy + ey),
    ]
    pygame.draw.polygon(surface, WHEEL_COLOR, pts)
    pygame.draw.polygon(surface, BLACK, pts, 1)


def draw_obstacles(surface, obstacles):
    for r in obstacles:
        pygame.draw.rect(surface, OBSTACLE_COLOR, r)
        pygame.draw.rect(surface, BLACK, r, 2)


def draw_lidar_world(surface, robot: Robot, hits_world):
    lidar_overlay = pygame.Surface((WORLD_W, WORLD_H), pygame.SRCALPHA)
    ray_color = (50, 180, 120, 80)

    for hx, hy, dist in hits_world:
        pygame.draw.line(
            lidar_overlay,
            ray_color,
            (robot.x, robot.y),
            (hx, hy),
            1,
        )
        pygame.draw.circle(lidar_overlay, LIDAR_POINT_COLOR, (int(hx), int(hy)), 2)

    surface.blit(lidar_overlay, (0, 0))


def draw_control_button(surface, rect, mouse_pos, label, status_on):
    hover = rect.collidepoint(mouse_pos)
    color = BUTTON_HOVER if hover else BUTTON_COLOR

    pygame.draw.rect(surface, color, rect, border_radius=10)
    pygame.draw.rect(surface, BLACK, rect, 3, border_radius=10)

    font = pygame.font.SysFont(None, 30, bold=True)
    text = font.render(label, True, BUTTON_TEXT)
    surface.blit(text, text.get_rect(center=rect.center))

    status = "ON" if status_on else "OFF"
    status_color = (0, 255, 0) if status_on else (255, 90, 90)

    status_font = pygame.font.SysFont(None, 24, bold=True)
    status_text = status_font.render(status, True, status_color)
    surface.blit(status_text, (rect.right - 50, rect.bottom - 24))


def draw_panel(surface, robot: Robot, hits_local, clock, mouse_pos, obstacles_on, sensor_noise_on):
    panel = pygame.Rect(WORLD_W, 0, SIDE_PANEL_W, WINDOW_H)
    pygame.draw.rect(surface, PANEL_BG, panel)

    # Buttons
    draw_control_button(surface, OBSTACLE_BUTTON_RECT, mouse_pos, "Toggle Obstacles", obstacles_on)
    draw_control_button(surface, NOISE_BUTTON_RECT, mouse_pos, "Sensor Noise", sensor_noise_on)

    font_title = pygame.font.SysFont(None, 34)
    font_text = pygame.font.SysFont(None, 25)
    font_small = pygame.font.SysFont(None, 21)

    y = 155
    x0 = WORLD_W + 20

    title = font_title.render("Sensors", True, BLACK)
    surface.blit(title, (x0, y))
    y += 40

    # Wheel encoders
    pygame.draw.line(surface, LIGHT_GRAY, (x0, y), (WINDOW_W - 20, y), 2)
    y += 12
    t = font_text.render("Wheel Encoders", True, BLUE)
    surface.blit(t, (x0, y))
    y += 34

    encoder_lines = [
        f"Left distance:  {robot.left_distance_meas:8.2f} px",
        f"Right distance: {robot.right_distance_meas:8.2f} px",
        f"Left ticks:     {robot.left_ticks}",
        f"Right ticks:    {robot.right_ticks}",
        f"v_l:            {robot.v_l:8.2f} px/s",
        f"v_r:            {robot.v_r:8.2f} px/s",
    ]
    for line in encoder_lines:
        txt = font_small.render(line, True, BLACK)
        surface.blit(txt, (x0 + 10, y))
        y += 24

    # IMU
    y += 8
    pygame.draw.line(surface, LIGHT_GRAY, (x0, y), (WINDOW_W - 20, y), 2)
    y += 12
    t = font_text.render("IMU", True, PURPLE)
    surface.blit(t, (x0, y))
    y += 34

    imu_lines = [
        f"ax (body):      {robot.imu_ax_body:8.2f} px/s^2",
        f"ay (body):      {robot.imu_ay_body:8.2f} px/s^2",
        f"gyro z:         {robot.imu_gyro_z:8.3f} rad/s",
        f"robot v:        {robot.v:8.2f} px/s",
        f"robot omega:    {robot.omega:8.3f} rad/s",
    ]
    for line in imu_lines:
        txt = font_small.render(line, True, BLACK)
        surface.blit(txt, (x0 + 10, y))
        y += 24

    # LiDAR mini-window
    y += 10
    pygame.draw.line(surface, LIGHT_GRAY, (x0, y), (WINDOW_W - 20, y), 2)
    y += 12
    t = font_text.render("LiDAR Point Cloud", True, GREEN)
    surface.blit(t, (x0, y))

    draw_pointcloud(surface, hits_local)

    # Footer
    fps_txt = font_small.render(f"FPS: {clock.get_fps():.1f}", True, BLACK)
    surface.blit(fps_txt, (x0, WINDOW_H - 30))


def draw_pointcloud(surface, hits_local):
    pygame.draw.rect(surface, (252, 252, 252), POINTCLOUD_RECT)
    pygame.draw.rect(surface, BLACK, POINTCLOUD_RECT, 2)

    cx = POINTCLOUD_RECT.centerx
    cy = POINTCLOUD_RECT.centery
    scale = (POINTCLOUD_RECT.width * 0.42) / LIDAR_RANGE

    pygame.draw.line(surface, LIGHT_GRAY, (POINTCLOUD_RECT.left + 10, cy), (POINTCLOUD_RECT.right - 10, cy), 1)
    pygame.draw.line(surface, LIGHT_GRAY, (cx, POINTCLOUD_RECT.top + 10), (cx, POINTCLOUD_RECT.bottom - 10), 1)

    pygame.draw.circle(surface, BLUE, (cx, cy), 5)

    for lx, ly, dist in hits_local:
        px = int(cx + lx * scale)
        py = int(cy - ly * scale)
        if POINTCLOUD_RECT.collidepoint(px, py):
            pygame.draw.circle(surface, RED, (px, py), 2)

    font = pygame.font.SysFont(None, 20)
    txt1 = font.render("Robot-centered LiDAR view", True, BLACK)
    txt2 = font.render("+x forward, +y left", True, BLACK)
    surface.blit(txt1, (POINTCLOUD_RECT.left + 10, POINTCLOUD_RECT.top + 8))
    surface.blit(txt2, (POINTCLOUD_RECT.left + 10, POINTCLOUD_RECT.top + 28))


def resolve_collisions(robot: Robot, obstacles):
    robot_rect = pygame.Rect(
        robot.x - ROBOT_RADIUS,
        robot.y - ROBOT_RADIUS,
        2 * ROBOT_RADIUS,
        2 * ROBOT_RADIUS,
    )

    for obs in obstacles:
        if robot_rect.colliderect(obs):
            robot.x -= math.cos(robot.theta) * 6
            robot.y -= math.sin(robot.theta) * 6
            robot.v_l *= 0.4
            robot.v_r *= 0.4
            break


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("Differential Drive Robot Simulator")
    clock = pygame.time.Clock()

    robot = Robot(x=WORLD_W * 0.35, y=WORLD_H * 0.5, theta=0.0)
    obstacles_on = False
    sensor_noise_on = False
    obstacles = []

    font = pygame.font.SysFont(None, 24)
    running = True

    while running:
        dt = clock.tick(FPS) / 1000.0
        if dt <= 0:
            dt = DT

        mouse_pos = pygame.mouse.get_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if OBSTACLE_BUTTON_RECT.collidepoint(event.pos):
                    obstacles_on = not obstacles_on
                    if obstacles_on:
                        obstacles = generate_obstacles(robot)
                    else:
                        obstacles = []

                elif NOISE_BUTTON_RECT.collidepoint(event.pos):
                    sensor_noise_on = not sensor_noise_on

        keys = pygame.key.get_pressed()
        drive_from_keyboard(robot, keys, dt)
        robot.update(dt, sensor_noise_on)

        if obstacles_on:
            resolve_collisions(robot, obstacles)

        hits_local, hits_world = cast_lidar(
            robot,
            obstacles if obstacles_on else [],
            sensor_noise_on
        )

        # Background
        screen.fill(BG_COLOR)
        world_rect = pygame.Rect(0, 0, WORLD_W, WORLD_H)
        pygame.draw.rect(screen, WORLD_BG, world_rect)
        pygame.draw.rect(screen, BLACK, world_rect, 2)

        # Obstacles
        if obstacles_on:
            draw_obstacles(screen, obstacles)

        # LiDAR in world
        draw_lidar_world(screen, robot, hits_world)

        # Robot
        draw_robot(screen, robot)

        help_text = "UP/DOWN: speed   LEFT/RIGHT: turn   SPACE: stop"
        txt = font.render(help_text, True, BLACK)
        screen.blit(txt, (18, 14))

        # Side panel
        draw_panel(
            screen,
            robot,
            hits_local,
            clock,
            mouse_pos,
            obstacles_on,
            sensor_noise_on,
        )

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
