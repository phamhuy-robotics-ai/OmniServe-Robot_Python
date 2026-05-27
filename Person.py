import matplotlib.patches as patches
import numpy as np


class Person:
    def __init__(
        self,
        x=None,
        y=None,
        v=1,
        radius=1.2,
        change_theta_time=1,
        color="blue",
        xlim=(-19.0, 19.0),
        ylim=(-19.0, 19.0),
    ):
        np.random.seed()
        self.xlim = xlim
        self.ylim = ylim
        self.x = x
        self.y = y
        self.radius = radius
        if x is None and y is None:
            self.random_position()
        self.speed = v
        self.theta = np.random.random() * 2 * np.pi - np.pi
        self.color = color
        self.patch = None
        self.change_theta_time = change_theta_time
        self.obstacles = []  # Danh sách vật cản để tránh

        self.patch = patches.Circle(
            (self.x, self.y),
            self.radius,
            facecolor=self.color,
            edgecolor="black",
            linewidth=1.5,
            alpha=0.8,
        )

    def set_obstacles(self, obstacles):
        """Cài đặt danh sách vật cản để người tránh"""
        self.obstacles = obstacles

    def get_obs(self):
        return {
            "shape": self.patch,
            "type": "circle-person",
            "obs": True,
            "label": None,
        }

    def check_collision(self, new_x, new_y):
        """Kiểm tra xem vị trí mới có va chạm với vật cản không"""
        for obs in self.obstacles:
            if not obs["obs"]:  # Bỏ qua nếu không phải vật cản
                continue

            # Bỏ qua chính mình (so sánh object reference)
            if obs["shape"] == self.patch:
                continue

            if obs["type"] == "circle" or obs["type"] == "circle-person":
                center = obs["shape"].center
                obs_radius = obs["shape"].radius
                dist = np.hypot(new_x - center[0], new_y - center[1])
                if dist < (self.radius + obs_radius + 0.3):  # Thêm margin 0.3m
                    return True

            elif obs["type"] == "rect":
                bbox = obs["shape"].get_bbox()
                # Tìm điểm gần nhất trên hình chữ nhật
                closest_x = np.clip(new_x, bbox.xmin, bbox.xmax)
                closest_y = np.clip(new_y, bbox.ymin, bbox.ymax)
                dist = np.hypot(new_x - closest_x, new_y - closest_y)
                if dist < (self.radius + 0.3):  # Thêm margin 0.3m
                    return True
        return False

    def move(self, dt):
        if self.change_theta_time <= 0:
            self.change_theta_time = np.random.uniform(5.0, 10.0)
            self.theta += np.random.random() * 2 * np.pi - np.pi
            self.theta = normalize_angle(self.theta)
        self.change_theta_time -= dt

        # Tính vị trí mới
        new_x = self.x + self.speed * np.cos(self.theta) * dt
        new_y = self.y + self.speed * np.sin(self.theta) * dt

        # Kiểm tra va chạm với vật cản
        if self.check_collision(new_x, new_y):
            # Đổi hướng nếu va chạm
            self.theta += np.random.uniform(-np.pi / 2, np.pi / 2)
            self.theta = normalize_angle(self.theta)
            self.change_theta_time = 0.1  # Đổi hướng sớm hơn
        else:
            # Cập nhật vị trí nếu không va chạm
            self.x = new_x
            self.y = new_y

        self.normalize_position()
        self.patch.center = (self.x, self.y)

    def random_position(self):
        self.x = np.random.uniform(self.xlim[0], self.xlim[1])
        self.y = np.random.uniform(self.ylim[0], self.ylim[1])
        self.normalize_position()

    def normalize_position(self):
        self.x = np.clip(self.x, self.xlim[0] + self.radius, self.xlim[1] - self.radius)
        self.y = np.clip(self.y, self.ylim[0] + self.radius, self.ylim[1] - self.radius)


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
