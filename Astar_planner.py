import numpy as np
import math
import heapq
import matplotlib.patches as patches


class AStarPlanner:
    def __init__(self, map_xlim, map_ylim, obstacles, robot, grid_res=3):
        self.map_xlim = map_xlim
        self.map_ylim = map_ylim
        self.obstacles = obstacles
        self.robot = robot
        self.grid_res = float(grid_res)
        self.occ = None
        self.nx = 0
        self.ny = 0
        self.xmin = 0.0
        self.ymin = 0.0
        self._grid_built = False

        print("A*: Building occupancy grid...")
        self._build_occupancy_grid()
        self._grid_built = True
        print(f"A*: Grid built - {self.nx}x{self.ny} cells")

    def plan(self, start_xy, goal_xy):

        start_ij = self._world_to_grid(*start_xy)
        goal_ij = self._world_to_grid(*goal_xy)
        path_ij = self._astar_search(start_ij, goal_ij)
        if path_ij is None:
            return None
        path_xy = [self._grid_to_world(i, j) for (i, j) in path_ij]
        return np.asarray(path_xy, dtype=float)

    def rebuild_grid(self):
        print("A*: Rebuilding occupancy grid...")
        self._build_occupancy_grid()
        self._grid_built = True

    def _build_occupancy_grid(self):
        xmin, xmax = self.map_xlim
        ymin, ymax = self.map_ylim
        res = self.grid_res
        nx = int(round((xmax - xmin) / res)) + 1
        ny = int(round((ymax - ymin) / res)) + 1
        occ = np.zeros((nx, ny), dtype=bool)
        margin = max(self.robot.robot_length, self.robot.robot_width) / 2.0 + 0.3
        for i in range(nx):
            x = xmin + i * res
            for j in range(ny):
                y = ymin + j * res
                if self._point_in_obstacle_inflated(x, y, margin):
                    occ[i, j] = True
        self.occ = occ
        self.nx, self.ny = nx, ny
        self.xmin, self.ymin = xmin, ymin

    def _point_in_obstacle_inflated(self, x, y, margin):
        p = np.array([x, y], dtype=float)
        for obs in self.obstacles.obstacles:
            if obs["obs"] == False:
                continue
            if obs["type"] == "circle" or obs["type"] == "circle-person":
                # Handle both tuple and circle object
                if hasattr(obs["shape"], "center"):
                    c = np.array(obs["shape"].center, dtype=float)
                    r = obs["shape"].radius + margin
                else:
                    # Fallback if shape doesn't have proper attributes
                    continue
                if np.linalg.norm(p - c) <= r:
                    return True
            elif obs["type"] == "rect":
                try:
                    bbox = obs["shape"].get_bbox()
                    if (
                        bbox.xmin - margin <= x <= bbox.xmax + margin
                        and bbox.ymin - margin <= y <= bbox.ymax + margin
                    ):
                        return True
                except Exception as e:
                    # Skip obstacles with invalid bbox
                    print(f"Warning: Could not get bbox for obstacle: {e}")
                    continue
        return False

    def _world_to_grid(self, x, y):
        i = int(round((x - self.xmin) / self.grid_res))
        j = int(round((y - self.ymin) / self.grid_res))
        i = np.clip(i, 0, self.nx - 1)
        j = np.clip(j, 0, self.ny - 1)
        return int(i), int(j)

    def _grid_to_world(self, i, j):
        x = self.xmin + i * self.grid_res
        y = self.ymin + j * self.grid_res
        return float(x), float(y)

    def _neighbors8(self, i, j):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                yield i + di, j + dj

    def _astar_search(self, start, goal):
        occ = self.occ
        nx, ny = self.nx, self.ny
        open_set = []
        heapq.heappush(open_set, (0.0, start))
        came_from = {start: None}
        g_score = {start: 0.0}
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = []
                node = current
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path
            ci, cj = current
            for ni, nj in self._neighbors8(ci, cj):
                if not (0 <= ni < nx and 0 <= nj < ny):
                    continue
                if occ[ni, nj]:
                    continue
                step = math.hypot(ni - ci, nj - cj)
                tentative_g = g_score[current] + step
                neighbor = (ni, nj)
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    h = math.hypot(goal[0] - ni, goal[1] - nj)
                    f = tentative_g + h
                    came_from[neighbor] = current
                    heapq.heappush(open_set, (f, neighbor))
        return None
