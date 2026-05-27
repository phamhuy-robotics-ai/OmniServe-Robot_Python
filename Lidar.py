import numpy as np
import matplotlib.patches as patches


def ray_rect_intersect(rx, ry, cosr, sinr, obs):
    bbox = obs.get_bbox()
    x_min, y_min = bbox.min
    x_max, y_max = bbox.max

    if cosr != 0:
        t1 = (x_min - rx) / cosr
        t2 = (x_max - rx) / cosr

    else:
        if rx < x_min or rx > x_max:
            return np.inf
        t1 = -np.inf
        t2 = np.inf

    if sinr != 0:
        t3 = (y_min - ry) / sinr
        t4 = (y_max - ry) / sinr
    else:
        if ry < y_min or ry > y_max:
            return np.inf
        t3 = -np.inf
        t4 = np.inf

    t_near_x = min(t1, t2)
    t_far_x = max(t1, t2)
    t_near_y = min(t3, t4)
    t_far_y = max(t3, t4)

    t_near = max(t_near_x, t_near_y)
    t_far = min(t_far_x, t_far_y)

    if t_near > t_far or t_far < 0:
        return np.inf
    if t_near < 0:
        return t_far
    return max(0, t_near)


def ray_circle_intersect(rx, ry, cosr, sinr, obs):
    cx, cy = obs.center
    r = obs.radius

    Lx = rx - cx
    Ly = ry - cy

    a = 1.0
    b = 2.0 * (Lx * cosr + Ly * sinr)
    c = Lx * Lx + Ly * Ly - r * r

    delta = b * b - 4 * a * c

    if delta < 0:
        return np.inf

    sqrt_delta = np.sqrt(delta)
    t1 = (-b - sqrt_delta) / (2 * a)
    t2 = (-b + sqrt_delta) / (2 * a)

    if t1 > 0:
        return t1
    elif t2 > 0:
        return t2
    else:
        return np.inf


class Lidar:
    def __init__(self, num_points=80, max_dis=5.0, noise_std=0.05):
        self.num_points = num_points
        self.max_dis = max_dis
        self.noise_std = noise_std
        self.angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
        self.scan_points = []

        self.min_distance = max_dis  # Khởi tạo = max_dis (5m), sẽ hiển thị xanh lúc đầu

    def scan(self, x, y, theta, obstacles):
        pts = []
        min_distance = np.inf
        for angle in self.angles:
            ray_angle = theta + angle
            cos_r = np.cos(ray_angle)
            sin_r = np.sin(ray_angle)

            min_dist = self.max_dis
            hit_found = False

            for obs in obstacles:
                dis = np.inf
                if obs["obs"] == False:
                    continue
                if obs["type"] == "rect":
                    dis = ray_rect_intersect(x, y, cos_r, sin_r, obs["shape"])
                elif obs["type"] == "circle" or obs["type"] == "circle-person":
                    dis = ray_circle_intersect(x, y, cos_r, sin_r, obs["shape"])

                if 0 < dis < min_dist:
                    min_dist = dis
                    hit_found = True

            if hit_found:
                min_distance = min(min_distance, min_dist)
                tx = x + min_dist * cos_r
                ty = y + min_dist * sin_r

                if self.noise_std > 0:
                    tx += np.random.normal(0, self.noise_std)
                    ty += np.random.normal(0, self.noise_std)

                pts.append((tx, ty))
            else:
                pts.append((x + self.max_dis * cos_r, y + self.max_dis * sin_r))

        if pts:
            pts = np.array(pts, dtype=float)
        else:
            pts = np.empty((0, 2), dtype=float)

        self.scan_points = pts
        self.min_distance = min_distance

        return pts, min_distance
