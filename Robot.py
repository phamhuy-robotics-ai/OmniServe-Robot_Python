import numpy as np
import matplotlib.patches as patches
import matplotlib.transforms as transforms


class Robot:
    def __init__(
        self,
        robot_length,
        robot_width,
        wheel_length,
        wheel_width,
        L,
        dt=0.1,
        color="green",
    ):
        self.x = 0.0
        self.y = 0.0

        self.L = L
        self.dt = dt

        self.robot_length = robot_length
        self.robot_width = robot_width
        self.wheel_width = wheel_width
        self.wheel_length = wheel_length

        self.mode = "control"
        self.v_l = 0.0
        self.v_r = 0.0
        self.v = 0.0
        self.omega = 0.0
        self.theta = 0.0

        self.path_x = []
        self.path_y = []
        self.max_path_points = 500

        self.x_goal = None
        self.y_goal = None

        self.safe_distance = max(self.robot_length, self.robot_width) / 2 + 0.3

        self.body = patches.Rectangle(
            (-self.robot_length / 2, -self.robot_width / 2),
            self.robot_length,
            self.robot_width,
            fill=True,
            facecolor=color,
            edgecolor="black",
            linewidth=2,
            zorder=5,
        )
        self.left_wheel = patches.Rectangle(
            (-self.wheel_length / 2, self.L / 2 - self.wheel_width / 2),
            self.wheel_length,
            self.wheel_width,
            fill=True,
            facecolor="orange",
            edgecolor="black",
            linewidth=2,
            zorder=5,
        )

        self.right_wheel = patches.Rectangle(
            (-self.wheel_length / 2, -self.L / 2 - self.wheel_width / 2),
            self.wheel_length,
            self.wheel_width,
            fill=True,
            facecolor="orange",
            edgecolor="black",
            linewidth=2,
            zorder=5,
        )

        self.arrow = patches.FancyArrowPatch(
            (0, 0), (0, 0), arrowstyle="->", color="red", mutation_scale=15, zorder=10
        )
        self.right_arrow = patches.FancyArrowPatch(
            (0, 0),
            (0, 0),
            arrowstyle="->",
            color="orange",
            mutation_scale=15,
            zorder=10,
        )

        self.left_arrow = patches.FancyArrowPatch(
            (0, 0), (0, 0), arrowstyle="->", color="blue", mutation_scale=15, zorder=10
        )

        # Lidar triangle visualization
        lidar_range = 5.0  # Triangle extends 5m in front
        lidar_width = 4.0  # Width at the base
        self.lidar_triangle = patches.Polygon(
            [
                (self.robot_length / 2, 0),  # Tip at robot front
                (self.robot_length / 2 + lidar_range, lidar_width / 2),  # Right corner
                (self.robot_length / 2 + lidar_range, -lidar_width / 2),  # Left corner
            ],
            fill=True,
            facecolor="green",
            edgecolor="green",
            alpha=0.3,
            linewidth=1.5,
            zorder=1,
        )

    def update_position(self):
        self.v = (self.v_r + self.v_l) / 2.0
        self.omega = (self.v_r - self.v_l) / self.L

        self.x += self.v * np.cos(self.theta) * self.dt
        self.y += self.v * np.sin(self.theta) * self.dt

        self.path_x.append(self.x)
        self.path_y.append(self.y)

        if len(self.path_x) > self.max_path_points:
            self.path_x.pop(0)
            self.path_y.pop(0)

        self.theta += self.omega * self.dt
        self.theta = normalize_angle(self.theta)

    def draw(self, ax):
        # Xóa tam giác Lidar - không vẽ nó
        # if self.lidar_triangle not in ax.patches:
        #     ax.add_patch(self.lidar_triangle)
        if self.body not in ax.patches:
            ax.add_patch(self.body)
        if self.arrow not in ax.artists:
            ax.add_artist(self.arrow)

        if self.left_wheel not in ax.patches:
            ax.add_patch(self.left_wheel)
        if self.right_wheel not in ax.patches:
            ax.add_patch(self.right_wheel)

        if self.left_arrow not in ax.artists:
            ax.add_artist(self.left_arrow)
        if self.right_arrow not in ax.artists:
            ax.add_artist(self.right_arrow)

    def update_pose(self, ax, scale=1.3):
        transform = (
            transforms.Affine2D().rotate(self.theta).translate(self.x, self.y)
            + ax.transData
        )
        self.arrow.set_positions((0, 0), (self.v * scale, 0))
        self.left_arrow.set_positions((0, self.L / 2), (self.v_l * scale, self.L / 2))
        self.right_arrow.set_positions(
            (0, -self.L / 2), (self.v_r * scale, -self.L / 2)
        )

        self.right_arrow.set_transform(transform)
        self.left_arrow.set_transform(transform)

        self.arrow.set_transform(transform)
        self.body.set_transform(transform)
        self.left_wheel.set_transform(transform)
        self.right_wheel.set_transform(transform)
        self.lidar_triangle.set_transform(transform)

    def set_position(self, x, y, theta=None):
        self.x = x
        self.y = y

        if theta is not None:
            self.theta = theta

    def forward(self):
        self.set_angular_verlocity(2.0, 2.0)

    def backward(self):
        self.set_angular_verlocity(-2.0, -2.0)

    def turn_left(self):
        self.set_angular_verlocity(0.5, 1.5)

    def turn_right(self):
        self.set_angular_verlocity(1.5, 0.5)

    def stop(self):
        self.set_angular_verlocity(0.0, 0.0)

    def set_angular_verlocity(self, v_l, v_r):
        self.v_l = v_l
        self.v_r = v_r

    def reset(self):
        self.x = -5.0
        self.y = 15.5
        self.theta = -np.pi / 2
        self.v_l = 0.0
        self.v_r = 0.0
        self.v = 0.0
        self.omega = 0.0
        self.path_x = []
        self.path_y = []
        self.x_goal = None
        self.y_goal = None
        self.mode = "control"

    def set_goal(self, x_goal, y_goal):
        self.x_goal = x_goal
        self.y_goal = y_goal

    def update_lidar_color(self, min_distance, max_distance=5.0):
        """
        Update lidar triangle color based on minimum distance
        Green (far: >= 3.5m) -> Yellow (medium: 2-3.5m) -> Red (close: < 2m)
        """
        # Handle case when no obstacles detected (min_distance = inf)
        if np.isinf(min_distance):
            # No obstacles detected - show green (safe)
            color = (0.0, 1.0, 0.0)
        else:
            # Threshold khoảng cách
            RED_THRESHOLD = 2.0  # Dưới 2m = đỏ (nguy hiểm)
            YELLOW_THRESHOLD = 3.5  # 2-3.5m = vàng (cảnh báo)

            if min_distance < RED_THRESHOLD:
                # Đỏ (nguy hiểm)
                color = (1.0, 0.0, 0.0)
            elif min_distance < YELLOW_THRESHOLD:
                # Vàng (cảnh báo) - chuyển dần từ đỏ sang vàng
                # min_distance: 2 -> 3.5, ratio từ 0 -> 1
                ratio = (min_distance - RED_THRESHOLD) / (
                    YELLOW_THRESHOLD - RED_THRESHOLD
                )
                r = 1.0
                g = ratio  # 0 -> 1
                b = 0.0
                color = (r, g, b)
            else:
                # Xanh lá (an toàn) - chuyển dần từ vàng sang xanh
                # min_distance: 3.5 -> 5, ratio từ 0 -> 1
                ratio = min(
                    1.0,
                    (min_distance - YELLOW_THRESHOLD)
                    / (max_distance - YELLOW_THRESHOLD),
                )
                r = 1.0 - ratio  # 1 -> 0
                g = 1.0
                b = 0.0
                color = (r, g, b)

        self.lidar_triangle.set_facecolor(color)
        self.lidar_triangle.set_edgecolor(color)


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
