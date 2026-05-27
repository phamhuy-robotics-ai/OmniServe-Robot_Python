# Pure_Astar_planner.py
import numpy as np
from Astar_planner import AStarPlanner


class PureAstarPlanner:
    """
    A* planner thuần túy - chỉ theo đường A*, dừng khi gặp vật cản động
    """

    def __init__(self, robot, obstacles, lidar, map_xlim, map_ylim, dt=0.1, grid_res=2):
        self.robot = robot
        self.obstacles = obstacles
        self.lidar = lidar
        self.dt = dt

        # Khởi tạo A* planner
        self.astar = AStarPlanner(
            map_xlim=map_xlim,
            map_ylim=map_ylim,
            obstacles=obstacles,
            robot=robot,
            grid_res=grid_res,
        )

        # State
        self.global_path = None
        self.current_waypoint_idx = 0
        self.waypoint_threshold = 1.0  # Khoảng cách để coi là đã đến waypoint

        # Dùng DWA để điều khiển đến waypoint (có recovery behavior)
        from DWA_planner import DWA_Planner

        self.dwa = DWA_Planner(
            robot=robot, obstacles=obstacles, lidar=lidar, dt=dt, predict_time=1.0
        )

        # Recovery state
        self.waiting_counter = 0
        self.max_waiting = 50  # Số frame chờ tối đa trước khi recovery
        self.recovery_mode = False
        self.recovery_counter = 0
        self.recovery_duration = 12  # Giảm từ 25 xuống 12

    def plan(self, start_xy, goal_xy):
        """
        Lập đường đi bằng A*
        """
        self.global_path = self.astar.plan(start_xy, goal_xy)
        self.current_waypoint_idx = 0
        return self.global_path

    def check_obstacle_ahead(self):
        """
        Kiểm tra xem có vật cản phía trước không
        Returns: True nếu có vật cản gần, False nếu không
        """
        safe_distance = self.robot.safe_distance + 0.5
        return self.lidar.min_distance < safe_distance

    def get_current_waypoint(self):
        """
        Lấy waypoint hiện tại cần đến
        """
        if self.global_path is None or len(self.global_path) == 0:
            return None

        # Bỏ qua các waypoint đã đến
        while self.current_waypoint_idx < len(self.global_path) - 1:
            wp = self.global_path[self.current_waypoint_idx]
            dist_to_wp = np.hypot(wp[0] - self.robot.x, wp[1] - self.robot.y)
            if dist_to_wp < self.waypoint_threshold:
                self.current_waypoint_idx += 1
            else:
                break

        if self.current_waypoint_idx < len(self.global_path):
            return tuple(self.global_path[self.current_waypoint_idx])
        else:
            return None

    def step(self):
        """
        Thực hiện một bước planning
        Returns: (v_l, v_r, status)
            - status: 'moving', 'waiting', 'reached', 'no_path', 'recovery'
        """
        if self.global_path is None or len(self.global_path) == 0:
            return None, None, "no_path"

        # Đang trong recovery mode
        if self.recovery_mode:
            self.recovery_counter += 1
            if self.recovery_counter >= self.recovery_duration:
                self.recovery_mode = False
                self.recovery_counter = 0
                self.waiting_counter = 0
                print("🔄 A* Recovery completed")
            else:
                v_l, v_r = self._recovery_behavior()
                return v_l, v_r, "recovery"

        # Kiểm tra vật cản
        if self.check_obstacle_ahead():
            self.waiting_counter += 1
            if self.waiting_counter >= self.max_waiting:
                # Chờ quá lâu, bắt đầu recovery
                print("⚠️ A* waited too long, starting recovery...")
                self.recovery_mode = True
                self.recovery_counter = 0
                v_l, v_r = self._recovery_behavior()
                return v_l, v_r, "recovery"
            # Có vật cản, dừng lại chờ
            return 0.0, 0.0, "waiting"
        else:
            self.waiting_counter = max(0, self.waiting_counter - 1)

        # Lấy waypoint hiện tại
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            # Đã đến đích
            return 0.0, 0.0, "reached"

        # Điều khiển đến waypoint bằng DWA (có recovery)
        v_l, v_r = self.dwa.plan(waypoint)
        return v_l, v_r, "moving"

    def _recovery_behavior(self):
        """
        Hành vi recovery: chủ yếu lùi thẳng, xoay nhẹ
        """
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            waypoint = (self.robot.x, self.robot.y)

        # Tính hướng đến waypoint
        goal_angle = np.arctan2(waypoint[1] - self.robot.y, waypoint[0] - self.robot.x)
        angle_diff = self._normalize_angle(goal_angle - self.robot.theta)

        # Lùi nhanh, xoay nhẹ
        v = -1.0
        w = np.sign(angle_diff) * 0.3  # Xoay rất nhẹ

        # Convert to wheel velocities
        v_l = v - (self.robot.L / 2) * w
        v_r = v + (self.robot.L / 2) * w

        return v_l, v_r

    def _normalize_angle(self, angle):
        return (angle + np.pi) % (2 * np.pi) - np.pi

    def clear_path(self):
        """Xóa đường đi hiện tại"""
        self.global_path = None
        self.current_waypoint_idx = 0

    def rebuild_grid(self):
        """Rebuild A* grid khi có thay đổi vật cản"""
        self.astar.rebuild_grid()

    def get_progress(self):
        """
        Lấy tiến trình hoàn thành đường đi
        Returns: (current_idx, total_waypoints)
        """
        if self.global_path is None:
            return 0, 0
        return self.current_waypoint_idx, len(self.global_path)
