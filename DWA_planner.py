# DWA_planner.py
import numpy as np
from matplotlib import patches


class DWA_Planner:
    def __init__(self, robot, obstacles, lidar, dt=0.1, predict_time=3):
        self.robot = robot
        self.obstacles = obstacles
        self.lidar = lidar
        self.dt = dt
        self.predict_time = predict_time
        # Robot constraints
        self.max_speed = 2.0  # max linear velocity (m/s)
        self.min_speed = -1.5  # min linear velocity (backwards)
        self.max_yawrate = 5  # max angular velocity (rad/s)
        self.max_accel = 0.7  # max linear acceleration (m/s^2)
        self.max_dyawrate = 5.0  # max angular acceleration (rad/s^2)
        # Sampling resolution - Tăng resolution để giảm số sample
        self.v_sample_res = 0.1  # linear velocity resolution (tăng từ 0.1)
        self.w_sample_res = 0.1  # angular velocity resolution (tăng từ 0.1)
        # Robot footprint radius for collision checking (approximate)
        self.robot_radius = (
            max(self.robot.robot_length, self.robot.robot_width) / 2 + 0.2
        )
        # Weights for evaluation function
        self.alpha = 1.25  # heading weight
        self.beta = 0.85  # distance weight
        self.gamma = 0.08  # velocity weight

        # Recovery behavior - khi bị kẹt
        self.stuck_counter = 0
        self.stuck_threshold = 15  # Số frame liên tiếp không di chuyển được
        self.recovery_mode = False
        self.recovery_counter = 0
        self.recovery_duration = 12  # Giảm từ 20 xuống 12 frame
        self.last_position = (robot.x, robot.y)
        self.min_movement_threshold = 0.05  # Ngưỡng di chuyển tối thiểu

    def plan(self, goal):
        x = self.robot.x
        y = self.robot.y
        theta = self.robot.theta

        # Kiểm tra xem robot có bị kẹt không
        movement = np.hypot(x - self.last_position[0], y - self.last_position[1])
        self.last_position = (x, y)

        # Nếu đang trong recovery mode
        if self.recovery_mode:
            self.recovery_counter += 1
            if self.recovery_counter >= self.recovery_duration:
                # Kết thúc recovery
                self.recovery_mode = False
                self.recovery_counter = 0
                self.stuck_counter = 0
                print("🔄 Recovery completed, resuming normal navigation")
            else:
                # Thực hiện recovery: lùi lại và xoay
                return self._recovery_behavior(goal)

        # Kiểm tra bị kẹt
        if movement < self.min_movement_threshold:
            self.stuck_counter += 1
            if self.stuck_counter >= self.stuck_threshold:
                print(f"⚠️ Robot stuck detected! Starting recovery...")
                self.recovery_mode = True
                self.recovery_counter = 0
                return self._recovery_behavior(goal)
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)

        v_current = (self.robot.v_l + self.robot.v_r) / 2.0
        omega_current = (self.robot.v_r - self.robot.v_l) / self.robot.L

        Vs = [self.min_speed, self.max_speed, -self.max_yawrate, self.max_yawrate]
        Vd = [
            max(self.min_speed, v_current - self.max_accel * self.dt),
            min(self.max_speed, v_current + self.max_accel * self.dt),
            max(-self.max_yawrate, omega_current - self.max_dyawrate * self.dt),
            min(self.max_yawrate, omega_current + self.max_dyawrate * self.dt),
        ]

        dw = [
            max(Vs[0], Vd[0]),
            min(Vs[1], Vd[1]),
            max(Vs[2], Vd[2]),
            min(Vs[3], Vd[3]),
        ]
        # Sampling velocities in dynamic window
        v_samples = np.arange(dw[0], dw[1] + self.v_sample_res, self.v_sample_res)
        w_samples = np.arange(dw[2], dw[3] + self.w_sample_res, self.w_sample_res)
        best_score = -np.inf
        best_v = 0.0
        best_w = 0.0
        for v in v_samples:
            for w in w_samples:
                traj = self.generate_trajectory(x, y, theta, v, w)
                # Evaluate trajectory
                to_goal_cost = self.calc_to_goal_cost(traj, goal)
                dist_cost = self.calc_obstacle_cost(traj)
                speed_cost = v  # encourage higher speed
                # If dist_cost == 0 means collision or too close, ignore this trajectory
                if dist_cost == 0:
                    continue
                score = (
                    self.alpha * to_goal_cost
                    + self.beta * dist_cost
                    + self.gamma * speed_cost
                )
                if score > best_score:
                    best_score = score
                    best_v = v
                    best_w = w
        # Convert best (v, w) to wheel velocities
        v_l = best_v - (self.robot.L / 2) * best_w
        v_r = best_v + (self.robot.L / 2) * best_w
        # Clamp to max wheel speeds (optional)
        v_l = np.clip(v_l, self.min_speed, self.max_speed)
        v_r = np.clip(v_r, self.min_speed, self.max_speed)

        # Nếu không tìm được trajectory hợp lệ, thử recovery
        if best_score == -np.inf:
            print("⚠️ No valid trajectory found! Trying recovery...")
            self.recovery_mode = True
            self.recovery_counter = 0
            return self._recovery_behavior(goal)

        return v_l, v_r

    def _recovery_behavior(self, goal):
        """
        Hành vi recovery khi robot bị kẹt:
        - Chủ yếu lùi lại, xoay nhẹ về hướng goal
        """
        x = self.robot.x
        y = self.robot.y
        theta = self.robot.theta

        # Tính hướng đến goal
        goal_angle = np.arctan2(goal[1] - y, goal[0] - x)
        angle_diff = self.normalize_angle(goal_angle - theta)

        # Kiểm tra vật cản phía sau bằng Lidar
        back_clear = self._check_back_clearance()

        # Chủ yếu lùi thẳng, chỉ xoay nhẹ
        if back_clear:
            v = -1.2  # Lùi nhanh hơn
            # Xoay rất nhẹ về hướng goal (chỉ 0.3 rad/s)
            w = np.sign(angle_diff) * 0.3
        else:
            # Phía sau có vật cản, xoay tại chỗ nhưng vừa phải
            v = 0.0
            w = np.sign(angle_diff) * 1.5

        # Convert to wheel velocities
        v_l = v - (self.robot.L / 2) * w
        v_r = v + (self.robot.L / 2) * w

        v_l = np.clip(v_l, self.min_speed, self.max_speed)
        v_r = np.clip(v_r, self.min_speed, self.max_speed)

        return v_l, v_r

    def _check_back_clearance(self):
        """Kiểm tra xem phía sau robot có trống không"""
        if self.lidar.scan_points is None or len(self.lidar.scan_points) == 0:
            return True  # Không có dữ liệu, giả sử an toàn

        x = self.robot.x
        y = self.robot.y
        theta = self.robot.theta

        # Điểm phía sau robot (1m phía sau)
        back_x = x - 1.0 * np.cos(theta)
        back_y = y - 1.0 * np.sin(theta)

        # Tính khoảng cách từ điểm phía sau đến các điểm Lidar
        distances = np.hypot(
            self.lidar.scan_points[:, 0] - back_x, self.lidar.scan_points[:, 1] - back_y
        )

        min_dist = np.min(distances)
        return min_dist > self.robot_radius + 0.3  # Cần khoảng trống ít nhất

    def generate_trajectory(self, x_init, y_init, theta_init, v, w):
        traj = []
        x = x_init
        y = y_init
        theta = theta_init
        time = 0.0
        while time <= self.predict_time:
            traj.append((x, y, theta))
            x += v * np.cos(theta) * self.dt
            y += v * np.sin(theta) * self.dt
            theta += w * self.dt
            theta = self.normalize_angle(theta)
            time += self.dt
        return traj

    def calc_to_goal_cost(self, traj, goal):
        x_goal, y_goal = goal
        x_end, y_end, _ = traj[-1]
        dist = np.hypot(x_goal - x_end, y_goal - y_end)
        return 1.0 / (dist + 1e-6)

    def calc_obstacle_cost(self, traj):
        """Tính khoảng cách an toàn từ quỹ đạo đến vật cản (dựa trên Lidar)"""
        if self.lidar.scan_points is None or len(self.lidar.scan_points) == 0:
            return self.robot_radius * 2  # Không có dữ liệu Lidar, giả sử an toàn

        min_clearance = float("inf")

        # Duyệt từng điểm trên quỹ đạo dự đoán
        for x, y, _ in traj:  # Lấy mẫu mỗi 3 điểm
            # Tính khoảng cách từ điểm này đến TẤT CẢ điểm Lidar
            distances = np.hypot(
                (self.lidar.scan_points[:, 0] - x), (self.lidar.scan_points[:, 1] - y)
            )

            # Tìm khoảng cách đến điểm Lidar GẦN NHẤT
            min_dist_to_obstacle = np.min(distances)

            # Tính khoảng cách an toàn (trừ bán kính robot)
            clearance = min_dist_to_obstacle - self.robot_radius

            # Nếu va chạm -> loại quỹ đạo này
            if clearance <= 0:
                return 0.0  # Collision

            # Lưu khoảng cách an toàn nhỏ nhất
            if clearance < min_clearance:
                min_clearance = clearance

        return np.tanh(min_clearance)

    def distance_to_obstacle(self, point, obs):
        p = np.array(point)
        if isinstance(obs, patches.Circle):
            center = np.array(obs.center)
            radius = obs.radius
            return np.linalg.norm(p - center) - radius
        elif isinstance(obs, patches.Rectangle):
            bbox = obs.get_bbox()
            clamped_x = np.clip(p[0], bbox.xmin, bbox.xmax)
            clamped_y = np.clip(p[1], bbox.ymin, bbox.ymax)
            closest = np.array([clamped_x, clamped_y])
            return np.linalg.norm(p - closest)
        else:
            return float("inf")

    def normalize_angle(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi
