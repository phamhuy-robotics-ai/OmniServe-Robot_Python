# Hybrid_planner.py
import numpy as np
from Astar_planner import AStarPlanner
from DWA_planner import DWA_Planner


class HybridPlanner:
    """
    Hybrid planner kết hợp A* (global planning) và DWA (local planning)
    - A* tạo đường đi toàn cục tránh vật cản tĩnh
    - DWA điều khiển cục bộ theo đường A* và tránh vật cản động
    """

    def __init__(self, robot, obstacles, lidar, map_xlim, map_ylim, dt=0.1, grid_res=2):
        self.robot = robot
        self.obstacles = obstacles
        self.lidar = lidar

        # Khởi tạo A* planner cho global path
        self.astar = AStarPlanner(
            map_xlim=map_xlim,
            map_ylim=map_ylim,
            obstacles=obstacles,
            robot=robot,
            grid_res=grid_res,
        )

        # Khởi tạo DWA planner cho local control (đã có recovery)
        self.dwa = DWA_Planner(
            robot=robot, obstacles=obstacles, lidar=lidar, dt=dt, predict_time=1.0
        )

        # State
        self.global_path = None
        self.current_waypoint_idx = 0
        self.lookahead_distance = 5.0

        # Recovery state cho hybrid
        self.stuck_counter = 0
        self.stuck_threshold = 20
        self.last_position = (robot.x, robot.y)

    def plan(self, start_xy, goal_xy):
        """
        Lập đường đi toàn cục bằng A*
        """
        self.global_path = self.astar.plan(start_xy, goal_xy)
        self.current_waypoint_idx = 0
        return self.global_path

    def get_local_goal(self):
        """
        Lấy local goal từ global path để DWA follow
        Sử dụng lookahead distance để chọn waypoint phía trước
        """
        if self.global_path is None or len(self.global_path) == 0:
            return None

        # Bỏ qua các waypoint đã qua
        while self.current_waypoint_idx < len(self.global_path) - 1:
            wp = self.global_path[self.current_waypoint_idx]
            dist_to_wp = np.hypot(wp[0] - self.robot.x, wp[1] - self.robot.y)
            if dist_to_wp < 2.0:  # Đã gần waypoint này
                self.current_waypoint_idx += 1
            else:
                break

        # Tìm waypoint tốt nhất trong lookahead distance
        best_waypoint_idx = self.current_waypoint_idx

        for i in range(
            self.current_waypoint_idx,
            min(self.current_waypoint_idx + 10, len(self.global_path)),
        ):
            wp = self.global_path[i]
            dist_to_wp = np.hypot(wp[0] - self.robot.x, wp[1] - self.robot.y)
            if dist_to_wp <= self.lookahead_distance:
                best_waypoint_idx = i
            else:
                break

        if best_waypoint_idx < len(self.global_path):
            return tuple(self.global_path[best_waypoint_idx])
        else:
            # Trả về điểm cuối
            return tuple(self.global_path[-1])

    def step(self):
        """
        Thực hiện một bước planning
        Returns: (v_l, v_r) hoặc None nếu không có global path
        """
        local_goal = self.get_local_goal()
        if local_goal is None:
            return None

        # Kiểm tra stuck và replan nếu cần
        movement = np.hypot(
            self.robot.x - self.last_position[0], self.robot.y - self.last_position[1]
        )
        self.last_position = (self.robot.x, self.robot.y)

        if movement < 0.03:
            self.stuck_counter += 1
            if self.stuck_counter >= self.stuck_threshold:
                print("🔄 Hybrid: Robot stuck, replanning path...")
                # Replan từ vị trí hiện tại
                if self.global_path is not None and len(self.global_path) > 0:
                    final_goal = tuple(self.global_path[-1])
                    self.plan((self.robot.x, self.robot.y), final_goal)
                self.stuck_counter = 0
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)

        # Dùng DWA để điều khiển đến local goal (DWA có recovery riêng)
        v_l, v_r = self.dwa.plan(local_goal)
        return v_l, v_r

    def clear_path(self):
        """Xóa đường đi hiện tại"""
        self.global_path = None
        self.current_waypoint_idx = 0

    def rebuild_grid(self):
        """Rebuild A* grid khi có thay đổi vật cản"""
        self.astar.rebuild_grid()
