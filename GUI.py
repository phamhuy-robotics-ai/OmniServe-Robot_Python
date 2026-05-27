from Obstacles import Obstacles
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from Robot import Robot
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
from Lidar import Lidar
from DWA_planner import DWA_Planner
from Person import Person


class GUI:
    def __init__(self):
        self.root = tk.Tk()
        self.num_persons = 3
        self.persons = []

        # --- Person behavior config (blue circles) ---
        # probability a person will stand still on a given update tick
        self.person_pause_prob = 0.1  # 0.0 = continuous movement, no pause
        # pause duration range in seconds
        self.person_pause_time_range = (0.5, 2.0)
        self.root.title("Robot Show")
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.ax.set_facecolor("white")
        self.ax.set_title("Robot Show")
        self.ax.set_xlim(-25, 25)
        self.ax.set_ylim(-20, 20)
        self.ax.set_aspect("equal")
        self.ax.grid(True, alpha=0.3)
        self.planning_mode = "dwa"
        # Planning mode riêng cho từng robot (tránh xung đột khi 2 robot chạy 2 thuật toán khác nhau)
        self.planning_mode1 = "dwa"
        self.planning_mode2 = "dwa"
        self.astar = None  # tránh lỗi nếu lỡ gọi change_althorigm()
        (self.goal_marker,) = self.ax.plot(
            [], [], "gx", markersize=12, label="Goal Robot 1"
        )
        (self.goal_marker2,) = self.ax.plot(
            [], [], "mx", markersize=12, label="Goal Robot 2"
        )

        self.obstacles = Obstacles()
        (self.path_line,) = self.ax.plot(
            [], [], "g--", linewidth=1.5, label="Robot 1 Path", zorder=2, alpha=0.6
        )

        # Robot 1
        self.robot1 = Robot(
            robot_length=1.5,
            robot_width=0.8,
            wheel_length=0.8,
            wheel_width=0.4,
            L=1.2,
            dt=0.1,
            color="green",
        )

        # Robot 2
        self.robot2 = Robot(
            robot_length=1.5,
            robot_width=0.8,
            wheel_length=0.8,
            wheel_width=0.4,
            L=1.2,
            dt=0.1,
            color="purple",
        )
        self.robot2.set_position(-14, -5)
        (self.path_line2,) = self.ax.plot(
            [], [], "m--", linewidth=1.5, label="Robot 2 Path", zorder=2, alpha=0.6
        )

        # Giảm số điểm Lidar để tăng hiệu suất
        self.lidar = Lidar(num_points=70, max_dis=5.0, noise_std=0.05)
        self.lidar2 = Lidar(num_points=70, max_dis=5.0, noise_std=0.05)
        # Scatter plots cho Lidar với gradient màu (xanh = xa/an toàn, đỏ = gần/nguy hiểm)
        # 'RdYlGn_r': Red (2m-gần) → Orange/Yellow (3.5m) → Green (5m-xa)
        self.lidar_scan_points = self.ax.scatter(
            [], [], s=8, alpha=0.6, cmap="RdYlGn_r", vmin=2.0, vmax=5.0, zorder=5
        )
        self.lidar2_scan_points = self.ax.scatter(
            [], [], s=8, alpha=0.6, cmap="RdYlGn_r", vmin=2.0, vmax=5.0, zorder=5
        )

        # DWA planners (local)
        self.dwa = DWA_Planner(
            robot=self.robot1,
            obstacles=self.obstacles,
            lidar=self.lidar,
            dt=0.1,
            predict_time=1.0,
        )
        self.dwa2 = DWA_Planner(
            robot=self.robot2,
            obstacles=self.obstacles,
            lidar=self.lidar2,
            dt=0.1,
            predict_time=1.0,
        )

        # --- Add static obstacles here ---
        # 3x3 grid layout: tables evenly spaced, centered in the map
        # Tables at: (-10,10), (0,10), (10,10) / (-10,0), (0,0), (10,0) / (-10,-10), (0,-10), (10,-10)
        # Shelves 5 units in front (above in y direction): (-10,15), (0,15), (10,15) / (-10,5), (0,5), (10,5) / (-10,-5), (0,-5), (10,-5)

        # Shelves (3x3 grid, 5 units in front of tables, 3x3 size)
        # Row 3: y=15 (in front of y=10 tables)
        self.obstacles.add_rectangle(-11, -14, 2, 2, color="pink")
        self.obstacles.add_rectangle(-1, -14, 2, 2, color="pink")
        self.obstacles.add_rectangle(9, -14, 2, 2, color="pink")
        # Row 1: y=5 (in front of y=0 tables)
        self.obstacles.add_rectangle(-11, 6, 2, 2, color="pink")
        self.obstacles.add_rectangle(-1, 6, 2, 2, color="pink")
        self.obstacles.add_rectangle(9, 6, 2, 2, color="pink")
        # Row 2: y=-5 (in front of y=-10 tables)
        self.obstacles.add_rectangle(-11, -4, 2, 2, color="pink")
        self.obstacles.add_rectangle(-1, -4, 2, 2, color="pink")
        self.obstacles.add_rectangle(9, -4, 2, 2, color="pink")

        # Table positions (3x3 grid, evenly spaced, centered in map)
        # Row 1: y=10
        self.obstacles.add_circle(
            -10, 10, 1.2, color="yellow", label="B1", is_obs=False
        )
        self.obstacles.add_circle(0, 10, 1.2, color="yellow", label="B2", is_obs=False)
        self.obstacles.add_circle(10, 10, 1.2, color="yellow", label="B3", is_obs=False)
        # Row 2: y=0
        self.obstacles.add_circle(-10, 0, 1.2, color="yellow", label="B4", is_obs=False)
        self.obstacles.add_circle(0, 0, 1.2, color="yellow", label="B5", is_obs=False)
        self.obstacles.add_circle(10, 0, 1.2, color="yellow", label="B6", is_obs=False)
        # Row 3: y=-10
        self.obstacles.add_circle(
            -10, -10, 1.2, color="yellow", label="B7", is_obs=False
        )
        self.obstacles.add_circle(0, -10, 1.2, color="yellow", label="B8", is_obs=False)
        self.obstacles.add_circle(
            10, -10, 1.2, color="yellow", label="B9", is_obs=False
        )

        # Kitchen area (brown rectangle, positioned above shelves)
        self.obstacles.add_rectangle(-5, 18, 10, 2, color="#8B4513")

        # Boundary walls (màu đen)
        # Viền trái: x=-25, y=-20, width=0.5, height=40
        self.obstacles.add_rectangle(-25, -20, 0.5, 40, color="black", linewidth=0.0)
        # Viền trên: x=-25, y=19.5, width=50, height=0.5
        self.obstacles.add_rectangle(-25, 19.5, 50, 0.5, color="black", linewidth=0.0)
        # Viền phải: x=24.5, y=-20, width=0.5, height=40
        self.obstacles.add_rectangle(24.5, -20, 0.5, 40, color="black", linewidth=0.0)
        # Viền dưới: x=-25, y=-20, width=50, height=0.5 (sửa lại y từ -20.5 thành -20)
        self.obstacles.add_rectangle(-25, -20, 50, 0.5, color="black", linewidth=0.0)

        # --- Now initialize A* planners (Hybrid, PureAstar) after static obstacles ---
        from Hybrid_planner import HybridPlanner

        self.hybrid1 = HybridPlanner(
            robot=self.robot1,
            obstacles=self.obstacles,
            lidar=self.lidar,
            map_xlim=(-25, 25),
            map_ylim=(-20, 20),
            dt=0.1,
            grid_res=1,
        )
        self.hybrid2 = HybridPlanner(
            robot=self.robot2,
            obstacles=self.obstacles,
            lidar=self.lidar2,
            map_xlim=(-25, 25),
            map_ylim=(-20, 20),
            dt=0.1,
            grid_res=1,
        )

        from Pure_Astar_planner import PureAstarPlanner

        self.astar1 = PureAstarPlanner(
            robot=self.robot1,
            obstacles=self.obstacles,
            lidar=self.lidar,
            map_xlim=(-25, 25),
            map_ylim=(-20, 20),
            dt=0.1,
            grid_res=1,
        )
        self.astar2 = PureAstarPlanner(
            robot=self.robot2,
            obstacles=self.obstacles,
            lidar=self.lidar2,
            map_xlim=(-25, 25),
            map_ylim=(-20, 20),
            dt=0.1,
            grid_res=1,
        )

        self.planning_mode = "dwa"

        # Robot initial positions: in front of kitchen, facing outward (downward towards tables)
        # Kitchen at y=18 to y=20, robots positioned safely below kitchen
        # (KHÔNG vẽ ở đây - sẽ vẽ trong create_restaurant_layout sau khi canvas được tạo)
        self.robot1.set_position(-5, 15.5, -np.pi / 2)
        self.robot2.set_position(5, 15.5, -np.pi / 2)
        # Set initial direction facing downward (away from kitchen, towards tables)
        self.robot1.theta = -np.pi / 2
        self.robot2.theta = -np.pi / 2

        # Lưu vị trí ban đầu và vị trí bếp
        self.initial_pos1 = (-5, 15.5)
        self.initial_pos2 = (5, 15.5)
        self.kitchen_pos = (0, 15)  # Vị trí bếp

        # Trạng thái phục vụ cho từng robot
        # idle, going_to_kitchen, at_kitchen, going_to_table, at_table, returning
        self.serving_state1 = "idle"
        self.serving_state2 = "idle"
        self.target_table1 = None
        self.target_table2 = None
        self.target_table_pos1 = None
        self.target_table_pos2 = None

        # KHÔNG gọi draw() ở đây vì canvas chưa được tạo
        # self.robot1.draw(self.ax)
        # self.robot2.draw(self.ax)
        # self.ax.legend(loc='upper left', fontsize=8)
        # (moved to create_restaurant_layout)

        # A* path cho từng robot
        self.global_path1 = None
        self.current_waypoint_idx1 = 0
        (self.astar_path_line1,) = self.ax.plot(
            [], [], "g-", linewidth=2, label="A* Path 1", alpha=0.3, zorder=1
        )

        self.global_path2 = None
        self.current_waypoint_idx2 = 0
        (self.astar_path_line2,) = self.ax.plot(
            [], [], "m-", linewidth=2, label="A* Path 2", alpha=0.3, zorder=1
        )

        # Waypoints
        self.waypoints = []
        (self.waypoint_markers,) = self.ax.plot(
            [], [], "o", color="orange", markersize=8, label="Waypoints"
        )
        self.waypoint_texts = []  # List to store text annotations
        self.waypoint_marker_objects = []  # List to store individual marker objects
        self.add_waypoint_mode = False
        # When True: user is selecting multiple points on the map for a sequence run
        self.sequence_collecting = False
        self.running_sequence = False
        self.sequence_robot = None
        self.current_seq_idx = 0

        # Robot cuối cùng được yêu cầu
        self.last_requested_robot = None

    def change_althorigm(self):
        """Chuyển đổi giữa DWA thuần và DWA+A* hybrid"""
        if self.planning_mode == "dwa":
            # Chuyển sang mode hybrid
            self.planning_mode = "hybrid"
            self.btn_althorigm.config(text="hybrid", bg="#4CAF50", fg="white")
            print("Chuyển sang mode: Hybrid")

            # Khởi tạo A* nếu chưa có
            if self.astar is None:
                print("Khởi tạo A* planner...")
                from Astar_planner import AStarPlanner

                self.astar = AStarPlanner(
                    map_xlim=(-20, 20),
                    map_ylim=(-20, 20),
                    obstacles=self.obstacles,
                    robot=self.robot1,
                    grid_res=1,
                )
        else:
            # Chuyển về mode DWA thuần
            self.planning_mode = "dwa"
            self.btn_althorigm.config(
                text="ONLY DWA", bg="SystemButtonFace", fg="black"
            )
            print("Chuyển sang mode: DWA thuần")
            # Xóa đường A* nếu có
            self.astar_path_line1.set_data([], [])
            self.astar_path_line2.set_data([], [])
            self.global_path1 = None
            self.global_path2 = None
            self.canvas.draw_idle()

    def on_algorithm_change(self, event=None):
        """Đổi thuật toán theo robot đang được chọn (radio), tránh dùng chung 1 planning_mode."""
        selected = self.algorithm_var.get()
        selected_robot = (
            self.selected_goal_robot.get()
            if hasattr(self, "selected_goal_robot")
            else "robot1"
        )

        if selected == "DWA":
            mode = "dwa"
            print("Chuyển sang mode: DWA")
        elif selected == "A*":
            mode = "astar"
            print("Chuyển sang mode: A*")
        else:  # "hybrid"
            mode = "hybrid"
            print("Chuyển sang mode: Hybrid")

        if selected_robot == "robot1":
            self.planning_mode1 = mode
            self.astar_path_line1.set_data([], [])
            self.global_path1 = None
        else:
            self.planning_mode2 = mode
            self.astar_path_line2.set_data([], [])
            self.global_path2 = None

        # legacy (chỉ để debug/log)
        self.planning_mode = (
            self.planning_mode1 if selected_robot == "robot1" else self.planning_mode2
        )
        self.canvas.draw_idle()

    def sync_algorithm_dropdown(self):
        """Khi đổi radio Robot 1/2, combobox Algorithm sẽ hiển thị đúng thuật toán của robot đó."""
        if not hasattr(self, "algorithm_var") or not hasattr(
            self, "selected_goal_robot"
        ):
            return
        mode = (
            self.planning_mode1
            if self.selected_goal_robot.get() == "robot1"
            else self.planning_mode2
        )
        map_mode_to_ui = {"dwa": "DWA", "astar": "A*", "hybrid": "hybrid"}
        self.algorithm_var.set(map_mode_to_ui.get(mode, "DWA"))

    def _normalize_person_obstacle(self, person, label=None):
        """Ensure person obstacle dict is compatible with planners (counts as obstacle) and removable."""
        obs = person.get_obs()
        # Standardize fields so DWA/Lidar treat it as obstacle
        obs.setdefault("type", "circle-person")
        obs["type"] = "circle-person"
        obs["is_obs"] = True
        if label is not None:
            obs["label"] = label
        # Keep a back-reference for safe updates if needed
        person._obs_ref = obs
        return obs

    def add_person(self):
        self.num_persons += 1
        person = Person()
        # Person should avoid static obstacles; do not include itself yet
        person.set_obstacles(self.obstacles.obstacles)
        self.persons.append(person)

        # Insert person into obstacle list so robots & other people can avoid it
        obs = self._normalize_person_obstacle(person, label=f"P{self.num_persons}")
        self.obstacles.obstacles.append(obs)
        # Draw patch if not already drawn
        if "shape" in obs:
            self.ax.add_patch(obs["shape"])
        self.num_persons_label.config(text=f"Number of Persons: {self.num_persons}")

    def remove_person(self):
        if self.num_persons <= 0 or not self.persons:
            return
        # Remove the last person added
        person = self.persons.pop()
        self.num_persons -= 1
        # Remove the patch from the axes
        if hasattr(person, "patch") and person.patch in self.ax.patches:
            person.patch.remove()
        # Remove the corresponding obstacle
        for obs in self.obstacles.obstacles:
            if obs["type"] == "circle-person" and obs["shape"] is person.patch:
                self.obstacles.obstacles.remove(obs)
                break
        self.num_persons_label.config(text=f"Number of Persons: {self.num_persons}")
        self.canvas.draw_idle()

    def create_restaurant_layout(self):

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left frame - Plot
        left_frame = tk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()
        # Now safe to connect events and animation
        # (bỏ bind ở đây để tránh bind trùng; bind chính nằm cuối hàm trước khi tạo animation)
        # self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        # self.canvas.mpl_connect('button_press_event', self.onclick)
        # self.ani = FuncAnimation(self.fig, self.update, interval=100, blit=False, cache_frame_data=False)

        # Middle frame - Controls and Status (width=300)
        middle_frame = tk.Frame(main_frame, width=300)
        middle_frame.pack(side="left", fill="y", padx=(10, 0))
        middle_frame.pack_propagate(False)

        # Right frame - Waypoints (width=400)
        right_frame = tk.Frame(main_frame, width=400)
        right_frame.pack(side="right", fill="y", padx=(10, 0))
        right_frame.pack_propagate(False)

        # ============ CONTROLS FRAME (LÊN ĐẦU) ============
        control_frame = tk.LabelFrame(
            middle_frame, text="Controls", font=("Arial", 12, "bold"), padx=10, pady=15
        )
        control_frame.pack(fill="x", pady=(0, 10))

        btn_forward = tk.Button(
            control_frame,
            text="Forward",
            command=self.robot1.forward,
            width=10,
            height=2,
        )
        btn_forward.grid(row=0, column=1, pady=5)

        btn_left = tk.Button(
            control_frame,
            text="Left",
            command=self.robot1.turn_left,
            width=10,
            height=2,
        )
        btn_left.grid(row=1, column=0, pady=5, padx=5)
        btn_right = tk.Button(
            control_frame,
            text="Right",
            command=self.robot1.turn_right,
            width=10,
            height=2,
        )
        btn_right.grid(row=1, column=2, pady=5, padx=5)

        btn_backward = tk.Button(
            control_frame,
            text="Backward",
            command=self.robot1.backward,
            width=10,
            height=2,
        )
        btn_backward.grid(row=2, column=1, pady=5)

        btn_stop = tk.Button(
            control_frame,
            text="Stop",
            command=self.robot1.stop,
            width=10,
            height=2,
        )
        btn_stop.grid(row=1, column=1, pady=5)

        # Algorithm selection dropdown
        tk.Label(control_frame, text="Algorithm:", font=("Arial", 9)).grid(
            row=3, column=0, pady=5, sticky="e"
        )
        self.algorithm_var = tk.StringVar(value="DWA")
        self.algorithm_dropdown = ttk.Combobox(
            control_frame,
            textvariable=self.algorithm_var,
            values=["DWA", "A*", "hybrid"],
            state="readonly",
            width=12,
            font=("Arial", 9),
        )
        self.algorithm_dropdown.grid(row=3, column=1, pady=5, columnspan=2, sticky="ew")
        self.algorithm_dropdown.bind("<<ComboboxSelected>>", self.on_algorithm_change)

        btn_reset = tk.Button(
            control_frame,
            text="Reset",
            command=self.reset_robot,
            width=10,
            height=2,
        )
        btn_reset.grid(row=4, column=1, pady=5)

        # ============ SERVE TABLE FRAME (LÊN ĐẦU) ============
        self.table_frame = tk.LabelFrame(
            middle_frame,
            text="Table List",
            font=("Arial", 12, "bold"),
        )
        self.table_frame.pack(fill="x", pady=(0, 10))

        # Hiển thị trạng thái robots
        robot_status_frame = tk.Frame(self.table_frame)
        robot_status_frame.pack(padx=10, pady=5, fill="x")

        self.robot1_status_label = tk.Label(
            robot_status_frame,
            text="Robot 1: Rảnh",
            font=("Arial", 10, "bold"),
            fg="green",
        )
        self.robot1_status_label.pack(side="left", padx=5)

        self.robot2_status_label = tk.Label(
            robot_status_frame,
            text="Robot 2: Rảnh",
            font=("Arial", 10, "bold"),
            fg="green",
        )
        self.robot2_status_label.pack(side="left", padx=5)

        self.table_listbox = tk.Listbox(self.table_frame, height=9, font=("Arial", 10))
        for i in range(1, 10):
            self.table_listbox.insert(tk.END, f"Table B{i}")
        self.table_listbox.pack(padx=10, pady=5, fill="x")

        self.serve_button = tk.Button(
            self.table_frame,
            text="Serve",
            font=("Arial", 12, "bold"),
            bg="#4CAF50",
            fg="white",
            command=self.serve_table,
        )
        self.serve_button.pack(padx=10, pady=10, fill="x")

        # Nút nhận món - chỉ bật khi robot đã đến bếp
        self.receive_food_button = tk.Button(
            self.table_frame,
            text="Receive Food",
            font=("Arial", 12, "bold"),
            bg="#FF9800",
            fg="white",
            command=self.receive_food,
            state="disabled",
        )
        self.receive_food_button.pack(padx=10, pady=5, fill="x")

        # Nút xác nhận giao đồ - chỉ bật khi robot đã đến bàn
        self.confirm_delivery_button = tk.Button(
            self.table_frame,
            text="Confirm Delivery",
            font=("Arial", 12, "bold"),
            bg="#2196F3",
            fg="white",
            command=self.confirm_delivery,
            state="disabled",
        )
        self.confirm_delivery_button.pack(padx=10, pady=5, fill="x")

        # Robot Status Frame with 2 columns
        infor_frame = tk.LabelFrame(
            middle_frame,
            text="Robot Information",
            font=("Arial", 12, "bold"),
            padx=5,
            pady=5,
        )
        infor_frame.pack(fill="x", pady=(0, 10))

        # Create 2 columns for 2 robots
        robot1_col = tk.Frame(infor_frame)
        robot1_col.pack(side="left", fill="both", expand=True, padx=5)

        robot2_col = tk.Frame(infor_frame)
        robot2_col.pack(side="right", fill="both", expand=True, padx=5)

        # Robot 1 status
        tk.Label(
            robot1_col, text="Robot 1", font=("Arial", 11, "bold"), fg="green"
        ).pack()
        self.pos_label = tk.Label(
            robot1_col, text="Pos: (0.0, 0.0)", font=("Arial", 9), anchor="w"
        )
        self.pos_label.pack(fill="x", pady=2)
        self.theta_label = tk.Label(
            robot1_col, text="Angle: 0.0°", anchor="w", font=("Arial", 9)
        )
        self.theta_label.pack(fill="x", pady=2)
        self.vel_label = tk.Label(
            robot1_col, text="V: 0.0 m/s", anchor="w", font=("Arial", 9)
        )
        self.vel_label.pack(fill="x", pady=2)
        self.omega_label = tk.Label(
            robot1_col, text="ω: 0.0 rad/s", anchor="w", font=("Arial", 9)
        )
        self.omega_label.pack(fill="x", pady=2)
        self.obs_detect_label = tk.Label(
            robot1_col, text="Obs: inf m", anchor="w", font=("Arial", 9)
        )
        self.obs_detect_label.pack(fill="x", pady=2)
        self.warrning_label = tk.Label(
            robot1_col, text="Safe", anchor="w", font=("Arial", 9, "bold"), fg="green"
        )
        self.warrning_label.pack(fill="x", pady=2)
        self.mode_label = tk.Label(
            robot1_col, text="Mode: control", anchor="w", font=("Arial", 9)
        )
        self.mode_label.pack(fill="x", pady=2)

        # Robot 2 status
        tk.Label(
            robot2_col, text="Robot 2", font=("Arial", 11, "bold"), fg="purple"
        ).pack()
        self.pos_label2 = tk.Label(
            robot2_col, text="Pos: (0.0, 0.0)", font=("Arial", 9), anchor="w"
        )
        self.pos_label2.pack(fill="x", pady=2)
        self.theta_label2 = tk.Label(
            robot2_col, text="Angle: 0.0°", anchor="w", font=("Arial", 9)
        )
        self.theta_label2.pack(fill="x", pady=2)
        self.vel_label2 = tk.Label(
            robot2_col, text="V: 0.0 m/s", anchor="w", font=("Arial", 9)
        )
        self.vel_label2.pack(fill="x", pady=2)
        self.omega_label2 = tk.Label(
            robot2_col, text="ω: 0.0 rad/s", anchor="w", font=("Arial", 9)
        )
        self.omega_label2.pack(fill="x", pady=2)
        self.obs_detect_label2 = tk.Label(
            robot2_col, text="Obs: inf m", anchor="w", font=("Arial", 9)
        )
        self.obs_detect_label2.pack(fill="x", pady=2)
        self.warrning_label2 = tk.Label(
            robot2_col, text="Safe", anchor="w", font=("Arial", 9, "bold"), fg="green"
        )
        self.warrning_label2.pack(fill="x", pady=2)
        self.mode_label2 = tk.Label(
            robot2_col, text="Mode: control", anchor="w", font=("Arial", 9)
        )
        self.mode_label2.pack(fill="x", pady=2)

        self.dynamic_obs_frame = tk.LabelFrame(
            right_frame, text="Number of Persons", font=("Arial", 12, "bold")
        )

        self.dynamic_obs_frame.pack(fill="x", pady=10)

        self.num_persons_label = tk.Label(
            self.dynamic_obs_frame,
            text=f"Current: {self.num_persons}",
            font=("Arial", 10),
        )
        self.num_persons_label.pack(fill="x", pady=5)

        add_person_button = tk.Button(
            self.dynamic_obs_frame,
            command=self.add_person,
            text="+",
            font=("Arial", 12, "bold"),
            width=8,
        )
        add_person_button.pack(side="left", padx=15, pady=5)
        self.remove_person_button = tk.Button(
            self.dynamic_obs_frame,
            command=self.remove_person,
            text="-",
            font=("Arial", 12, "bold"),
            width=8,
        )
        self.remove_person_button.pack(side="right", padx=15, pady=5)

        # Waypoints frame
        self.waypoints_frame = tk.LabelFrame(
            right_frame,
            text="Robot Route",
            font=("Arial", 12, "bold"),
            padx=10,
            pady=10,
        )
        self.waypoints_frame.pack(fill="x", pady=10)

        # Listbox để hiển thị waypoints
        self.waypoints_listbox = tk.Listbox(
            self.waypoints_frame, height=10, font=("Arial", 10)
        )
        self.waypoints_listbox.pack(padx=5, pady=5, fill="x")

        # Buttons frame
        waypoint_buttons_frame = tk.Frame(self.waypoints_frame)
        waypoint_buttons_frame.pack(fill="x", pady=5)

        self.btn_add_waypoint = tk.Button(
            waypoint_buttons_frame,
            text="Add",
            command=self.toggle_add_waypoint,
            font=("Arial", 9),
            width=12,
        )
        self.btn_add_waypoint.pack(side="left", padx=3)

        tk.Button(
            waypoint_buttons_frame,
            text="Delete",
            command=self.delete_waypoint,
            font=("Arial", 9),
            width=10,
        ).pack(side="left", padx=3)

        tk.Button(
            waypoint_buttons_frame,
            text="Delete All",
            command=self.clear_waypoints,
            font=("Arial", 9),
            width=10,
        ).pack(side="left", padx=3)

        # Run sequence button
        sequence_frame = tk.Frame(self.waypoints_frame)
        sequence_frame.pack(fill="x", pady=5)

        self.btn_run_sequence = tk.Button(
            sequence_frame,
            text="▶ Run Sequence",
            command=self.run_sequence_button,
            font=("Arial", 10, "bold"),
            bg="#21F34F",
            fg="white",
            width=15,
        )
        self.btn_run_sequence.pack(side="left", padx=5)

        self.btn_stop_sequence = tk.Button(
            sequence_frame,
            text="⬛ Stop",
            command=self.stop_sequence,
            font=("Arial", 10, "bold"),
            bg="#F44336",
            fg="white",
            width=10,
            state="disabled",
        )
        self.btn_stop_sequence.pack(side="left", padx=5)

        # Robot Goal Frame with 2 columns
        goal_frame = tk.LabelFrame(
            right_frame, text="Robot Status", font=("Arial", 12, "bold"), padx=5, pady=5
        )
        goal_frame.pack(fill="x", pady=10)

        # Thêm radio button chọn robot vào đầu goal_frame
        self.selected_goal_robot = tk.StringVar(value="robot1")
        radio_goal_frame = tk.Frame(goal_frame)
        radio_goal_frame.pack(fill="x", pady=(0, 5))
        tk.Label(radio_goal_frame, text="Select", font=("Arial", 10, "bold")).pack(
            side="left", padx=(0, 8)
        )
        tk.Radiobutton(
            radio_goal_frame,
            text="Robot 1",
            variable=self.selected_goal_robot,
            value="robot1",
            font=("Arial", 10),
            command=self.sync_algorithm_dropdown,
        ).pack(side="left", padx=10)
        tk.Radiobutton(
            radio_goal_frame,
            text="Robot 2",
            variable=self.selected_goal_robot,
            value="robot2",
            font=("Arial", 10),
            command=self.sync_algorithm_dropdown,
        ).pack(side="left", padx=10)

        # Create 2 columns for 2 robots' goals
        goal1_col = tk.Frame(goal_frame)
        goal1_col.pack(side="left", fill="both", expand=True, padx=5)

        goal2_col = tk.Frame(goal_frame)
        goal2_col.pack(side="right", fill="both", expand=True, padx=5)

        # Robot 1 goal
        tk.Label(
            goal1_col, text="Robot 1", font=("Arial", 10, "bold"), fg="green"
        ).pack()
        self.goal_point_label = tk.Label(
            goal1_col, text="Goal: (None, None)", anchor="w", font=("Arial", 9)
        )
        self.goal_point_label.pack(fill="x", pady=2)

        self.goal_status_label = tk.Label(
            goal1_col,
            text="Status: N/A",
            anchor="w",
            font=("Arial", 9, "bold"),
        )
        self.goal_status_label.pack(fill="x", pady=2)
        self.dist_to_goal_label = tk.Label(
            goal1_col, text="Distance to Goal: N/A", anchor="w", font=("Arial", 9)
        )
        self.dist_to_goal_label.pack(fill="x", pady=2)

        # Robot 2 goal
        tk.Label(
            goal2_col, text="Robot 2", font=("Arial", 10, "bold"), fg="purple"
        ).pack()
        self.goal_point_label2 = tk.Label(
            goal2_col, text="Goal: (None, None)", anchor="w", font=("Arial", 9)
        )
        self.goal_point_label2.pack(fill="x", pady=2)

        self.goal_status_label2 = tk.Label(
            goal2_col,
            text="Status: N/A",
            anchor="w",
            font=("Arial", 9, "bold"),
        )
        self.goal_status_label2.pack(fill="x", pady=2)

        self.dist_to_goal_label2 = tk.Label(
            goal2_col, text="Distance to Goal: N/A", anchor="w", font=("Arial", 9)
        )
        self.dist_to_goal_label2.pack(fill="x", pady=2)

        # Obstacles already added in __init__, skip re-adding them

        self.persons = []
        for i in range(self.num_persons):
            ps = Person()
            ps.set_obstacles(
                self.obstacles.obstacles
            )  # Cài đặt vật cản cho người để tránh
            self.persons.append(ps)
            obs = self._normalize_person_obstacle(ps, label=f"P{i+1}")
            self.obstacles.obstacles.append(obs)

        self.obstacles.draw_all(self.ax)

        self.robot1.set_position(-5, 15.5)
        self.robot2.set_position(5, 15.5)
        # Set initial direction facing downward (away from kitchen, towards tables)
        self.robot1.theta = -np.pi / 2
        self.robot2.theta = -np.pi / 2

        self.robot1.draw(self.ax)
        self.robot2.draw(self.ax)

        self.ax.legend(loc="upper left", fontsize=8)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.canvas.mpl_connect("button_press_event", self.onclick)
        self.ani = FuncAnimation(
            self.fig, self.update, interval=100, blit=False, cache_frame_data=False
        )  # 100ms = 10 FPS

    def on_key(self, event):
        if event.key == "up":
            self.robot1.forward()
        elif event.key == "down":
            self.robot1.backward()
        elif event.key == "left":
            self.robot1.turn_left()
        elif event.key == "right":
            self.robot1.turn_right()
        elif event.key == " ":
            self.robot1.stop()

        self.robot1.mode = "control"

    def reset_robot(self):
        """Reset robot và xóa goal"""
        self.robot1.reset()
        self.robot2.reset()
        # Đặt robot 2 ở vị trí khác để không trùng với robot 1
        self.robot2.set_position(5, 15.5, -np.pi / 2)
        self.goal_marker.set_data([], [])
        self.goal_marker2.set_data([], [])
        self.astar_path_line1.set_data([], [])
        self.astar_path_line2.set_data([], [])
        self.global_path1 = None
        self.global_path2 = None
        self.current_waypoint_idx1 = 0
        self.current_waypoint_idx2 = 0
        self.goal_point_label.config(text="Goal: (None, None)")
        self.goal_status_label.config(text="Status: N/A", fg="black")
        self.goal_point_label2.config(text="Goal: (None, None)")
        self.goal_status_label2.config(text="Status: N/A", fg="black")

        # Reset trạng thái phục vụ
        self.serving_state1 = "idle"
        self.serving_state2 = "idle"
        self.target_table1 = None
        self.target_table2 = None
        self.target_table_pos1 = None
        self.target_table_pos2 = None

        # Reset các nút phục vụ
        self._update_service_buttons()

        self.canvas.draw_idle()

    def get_available_robot(self):
        # """Lấy robot rảnh, ưu tiên robot 1. Nếu cả 2 bận thì chọn robot có khoảng cách đến đích xa hơn"""
        # # Kiểm tra xem có robot nào đang chạy sequence không
        # robot1_running_sequence = self.running_sequence and self.sequence_robot == self.robot1
        # robot2_running_sequence = self.running_sequence and self.sequence_robot == self.robot2

        # # Nếu có robot đang chạy sequence, ưu tiên chọn robot không chạy sequence
        # if robot1_running_sequence and not robot2_running_sequence:
        #     return self.robot2, 'Robot 2 (Robot 1 đang chạy chuỗi)'
        # elif robot2_running_sequence and not robot1_running_sequence:
        #     return self.robot1, 'Robot 1 (Robot 2 đang chạy chuỗi)'
        # elif robot1_running_sequence and robot2_running_sequence:
        #     # Cả 2 đang chạy sequence (không nên xảy ra), không làm gì
        #     print("Cả 2 robot đang chạy chuỗi, không thể nhận nhiệm vụ mới!")
        #     return None, None

        # Kiểm tra robot rảnh
        # if self.robot1.mode == 'control':
        #     return self.robot1, 'Robot 1'
        # elif self.robot2.mode == 'control':
        #     return self.robot2, 'Robot 2'
        # else:
        #     # Cả 2 đều bận, chọn robot có khoảng cách đến đích xa hơn
        #     dist1 = float('inf')
        #     dist2 = float('inf')

        #     if self.robot1.x_goal is not None and self.robot1.y_goal is not None:
        #         dist1 = np.hypot(self.robot1.x_goal - self.robot1.x, self.robot1.y_goal - self.robot1.y)

        #     if self.robot2.x_goal is not None and self.robot2.y_goal is not None:
        #         dist2 = np.hypot(self.robot2.x_goal - self.robot2.x, self.robot2.y_goal - self.robot2.y)

        #     # Chọn robot có khoảng cách xa hơn để cập nhật mục tiêu
        #     if dist1 >= dist2:
        #         return self.robot, 'Robot 1 (cập nhật - xa hơn)'
        #     else:
        #         return self.robot2, 'Robot 2 (cập nhật - xa hơn)'
        # print(self.selected_goal_robot)
        if self.selected_goal_robot.get() == "robot1":
            return self.robot1, "Robot 1"
        elif self.selected_goal_robot.get() == "robot2":
            return self.robot2, "Robot 2"

    def toggle_add_waypoint(self):
        """Bật/tắt chế độ thêm waypoint bằng click"""
        self.add_waypoint_mode = not self.add_waypoint_mode
        if self.add_waypoint_mode:
            self.btn_add_waypoint.config(bg="#4CAF50", fg="white")
            print("Add waypoint mode: ON")
        else:
            self.btn_add_waypoint.config(bg="SystemButtonFace", fg="black")
            print("Add waypoint mode: OFF")

    def add_waypoint(self, x, y):
        """Thêm waypoint vào danh sách"""
        self.waypoints.append((x, y))
        self.update_waypoints_display()
        print(f"added waypoint {len(self.waypoints)-1}: ({x:.1f}, {y:.1f})")

    def delete_waypoint(self):
        """Xóa waypoint được chọn"""
        selection = self.waypoints_listbox.curselection()
        if selection:
            idx = selection[0]
            del self.waypoints[idx]
            self.update_waypoints_display()
            print(f"Deleted waypoint {idx}")

    def clear_waypoints(self):
        """Xóa tất cả waypoints"""
        self.waypoints = []
        self.update_waypoints_display()
        print("Deleted all waypoints")

    def update_waypoints_display(self):
        """Cập nhật hiển thị waypoints"""
        self.waypoints_listbox.delete(0, tk.END)
        for i, (x, y) in enumerate(self.waypoints):
            self.waypoints_listbox.insert(tk.END, f"{i}: ({x:.1f}, {y:.1f})")

        # Xóa các text annotation cũ
        for text in self.waypoint_texts:
            text.remove()
        self.waypoint_texts.clear()

        # Xóa các marker objects cũ
        for marker in self.waypoint_marker_objects:
            marker.remove()
        self.waypoint_marker_objects.clear()

        # Cập nhật markers trên plot
        if self.waypoints:
            wp_array = np.array(self.waypoints)

            # Vẽ waypoints với màu khác nhau: cam cho chưa qua, xám cho đã qua
            for i, (x, y) in enumerate(self.waypoints):
                # Xác định màu dựa trên vị trí trong sequence
                if self.running_sequence and i < self.current_seq_idx:
                    # Waypoint đã qua - màu xám
                    color = "gray"
                    edge_color = "gray"
                else:
                    # Waypoint chưa qua - màu cam
                    color = "orange"
                    edge_color = "orange"

                # Vẽ marker cho waypoint
                (marker,) = self.ax.plot(x, y, "o", color=color, markersize=8)
                self.waypoint_marker_objects.append(marker)

                # Thêm số thứ tự cho mỗi waypoint
                text = self.ax.text(
                    x,
                    y + 0.5,
                    str(i),
                    fontsize=8,
                    color=edge_color,
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    bbox=dict(
                        boxstyle="round,pad=0.3",
                        facecolor="white",
                        edgecolor=edge_color,
                        alpha=0.7,
                    ),
                )
                self.waypoint_texts.append(text)

        self.canvas.draw_idle()

    def run_sequence_button(self):
        """Run Sequence button behavior:
        - First click: enter 'pick points' mode (click on map to add multiple waypoints)
        - Second click: start running through the picked waypoints in order
        """
        # If already running, ignore (button should be disabled anyway)
        if getattr(self, "running_sequence", False):
            return

        # Step 1: Enter point-picking mode
        if not getattr(self, "sequence_collecting", False):
            # start a fresh chain
            self.waypoints = []
            self.update_waypoints_display()
            self.sequence_collecting = True
            self.add_waypoint_mode = True

            # UI feedback
            try:
                self.btn_add_waypoint.config(bg="#4CAF50", fg="white")
            except Exception:
                pass
            self.btn_run_sequence.config(text="✅ Start Sequence", bg="#FF9800")
            print(
                "Sequence pick mode: ON (click on map to add points). Press 'Start Sequence' to run."
            )
            return

        # Step 2: Start running through collected points
        if len(getattr(self, "waypoints", [])) == 0:
            print("⚠️ No points selected yet. Click on the map to add waypoints.")
            return

        # turn off picking mode and start
        self.sequence_collecting = False
        self.add_waypoint_mode = False
        try:
            self.btn_add_waypoint.config(bg="SystemButtonFace", fg="black")
        except Exception:
            pass
        # restore button style for running state (run_sequence() will disable it)
        self.btn_run_sequence.config(text="▶ Run Sequence", bg="#21F34F")
        self.run_sequence()

    def run_sequence(self):
        """Chạy chuỗi waypoints"""
        if not self.waypoints:
            print("There's no waypoints!")
            return

        # Lấy robot rảnh
        robot, robot_name = self.get_available_robot()
        if robot is None:
            print("Cannot run route - Both robots are busy!")
            return
        # Ensure we exit Add-waypoint mode when starting sequence
        if self.add_waypoint_mode:
            self.toggle_add_waypoint()
        self.sequence_robot = robot
        self.last_requested_robot = robot

        self.running_sequence = True
        self.current_seq_idx = 0
        self.btn_run_sequence.config(state="disabled")
        self.btn_stop_sequence.config(state="normal")

        # Set goal đầu tiên
        x, y = self.waypoints[0]

        # Lấy mode của robot đang chạy sequence
        robot_mode = (
            self.planning_mode1 if robot == self.robot1 else self.planning_mode2
        )

        # Thiết lập đường đi theo thuật toán đã chọn
        self._setup_sequence_path_for_waypoint(robot, x, y, robot_mode)

        self.sequence_robot.set_goal(x, y)
        self.sequence_robot.mode = "auto"

        # Sử dụng đúng marker cho từng robot
        if self.sequence_robot == self.robot1:
            self.goal_marker.set_data([x], [y])
        else:
            self.goal_marker2.set_data([x], [y])

        # Cập nhật goal label cho robot đang chạy sequence
        if self.sequence_robot == self.robot1:
            self.goal_point_label.config(text=f"WP 0: ({x:.1f}, {y:.1f})")
            self.goal_status_label.config(
                text=f"Status: Running Sequence ({robot_mode.upper()})", fg="Orange"
            )
        else:
            self.goal_point_label2.config(text=f"WP 0: ({x:.1f}, {y:.1f})")
            self.goal_status_label2.config(
                text=f"Status: Running Sequence ({robot_mode.upper()})", fg="Orange"
            )

        print(
            f"{robot_name} start running sequence {len(self.waypoints)} waypoints - Mode: {robot_mode.upper()}"
        )

    def _setup_sequence_path_for_waypoint(self, robot, x, y, robot_mode):
        """Thiết lập đường đi cho waypoint trong chuỗi theo thuật toán đã chọn"""
        start = (robot.x, robot.y)
        goal = (x, y)

        if robot_mode == "astar":
            if robot == self.robot1:
                if hasattr(self, "astar1"):
                    path = self.astar1.plan(start, goal)
                    self.global_path1 = path
                    if self.global_path1 is not None:
                        print(
                            f"✓ A* tìm được đường với {len(self.global_path1)} waypoints"
                        )
                        self.astar_path_line1.set_data(
                            self.global_path1[:, 0], self.global_path1[:, 1]
                        )
                        self.current_waypoint_idx1 = 0
                    else:
                        print("❌ A* không tìm được đường!")
                        self.astar_path_line1.set_data([], [])
            else:
                if hasattr(self, "astar2"):
                    path = self.astar2.plan(start, goal)
                    self.global_path2 = path
                    if self.global_path2 is not None:
                        print(
                            f"✓ A* tìm được đường với {len(self.global_path2)} waypoints"
                        )
                        self.astar_path_line2.set_data(
                            self.global_path2[:, 0], self.global_path2[:, 1]
                        )
                        self.current_waypoint_idx2 = 0
                    else:
                        print("❌ A* không tìm được đường!")
                        self.astar_path_line2.set_data([], [])
        elif robot_mode == "hybrid":
            if robot == self.robot1:
                if hasattr(self, "hybrid1"):
                    path = self.hybrid1.plan(start, goal)
                    self.global_path1 = path
                    if self.global_path1 is not None:
                        print(
                            f"✓ Hybrid tìm được đường với {len(self.global_path1)} waypoints"
                        )
                        self.astar_path_line1.set_data(
                            self.global_path1[:, 0], self.global_path1[:, 1]
                        )
                        self.current_waypoint_idx1 = 0
                    else:
                        print("❌ Hybrid không tìm được đường!")
                        self.astar_path_line1.set_data([], [])
            else:
                if hasattr(self, "hybrid2"):
                    path = self.hybrid2.plan(start, goal)
                    self.global_path2 = path
                    if self.global_path2 is not None:
                        print(
                            f"✓ Hybrid tìm được đường với {len(self.global_path2)} waypoints"
                        )
                        self.astar_path_line2.set_data(
                            self.global_path2[:, 0], self.global_path2[:, 1]
                        )
                        self.current_waypoint_idx2 = 0
                    else:
                        print("❌ Hybrid không tìm được đường!")
                        self.astar_path_line2.set_data([], [])
        else:  # DWA
            print(f"✓ Sử dụng DWA để di chuyển")
            if robot == self.robot1:
                self.global_path1 = None
                self.astar_path_line1.set_data([], [])
            else:
                self.global_path2 = None
                self.astar_path_line2.set_data([], [])

    def stop_sequence(self):
        """Dừng chạy chuỗi (hoặc hủy chế độ chọn điểm)"""
        # cancel picking mode if user was selecting points
        if getattr(self, "sequence_collecting", False):
            self.sequence_collecting = False
            self.add_waypoint_mode = False
            try:
                self.btn_add_waypoint.config(bg="SystemButtonFace", fg="black")
            except Exception:
                pass
            self.btn_run_sequence.config(text="▶ Run Sequence", bg="#21F34F")
            print("Sequence pick mode: OFF")
            return

        self.running_sequence = False
        if self.sequence_robot:
            self.sequence_robot.stop()
            self.sequence_robot.mode = "control"
        self.btn_run_sequence.config(state="normal")
        self.btn_run_sequence.config(text="▶ Run Sequence", bg="#21F34F")
        self.btn_stop_sequence.config(state="disabled")
        print("Đã dừng chạy chuỗi")

    def serve_table(self):
        """Xử lý khi nhấn nút Phục vụ - Robot đi đến bếp trước"""
        print("=" * 50)
        print("🔔 Serve Button pressed - Going to kitchen first!")
        print("=" * 50)
        try:
            selection = self.table_listbox.curselection()
            if not selection:
                print("⚠️  Please pick a table to serve!")
                return

            table_idx = selection[0]
            table_name = f"B{table_idx + 1}"

            # 3x3 grid table positions
            table_positions = {
                "B1": (-10, 10),
                "B2": (0, 10),
                "B3": (10, 10),
                "B4": (-10, 0),
                "B5": (0, 0),
                "B6": (10, 0),
                "B7": (-10, -10),
                "B8": (0, -10),
                "B9": (10, -10),
            }

            if table_name not in table_positions:
                print(f"❌ Table {table_name} not found!")
                return

            # Lấy robot theo radio button
            selected = (
                self.selected_goal_robot.get()
                if hasattr(self, "selected_goal_robot")
                else "robot1"
            )

            if selected == "robot1":
                robot = self.robot1
                robot_name = "Robot 1"
                self.target_table1 = table_name
                self.target_table_pos1 = table_positions[table_name]
                self.serving_state1 = "going_to_kitchen"
            else:
                robot = self.robot2
                robot_name = "Robot 2"
                self.target_table2 = table_name
                self.target_table_pos2 = table_positions[table_name]
                self.serving_state2 = "going_to_kitchen"

            self.last_requested_robot = robot
            robot_mode = (
                self.planning_mode1 if robot == self.robot1 else self.planning_mode2
            )

            # Đi đến bếp trước
            kx, ky = self.kitchen_pos
            print(f"✓ {robot_name} going to kitchen at ({kx}, {ky}) for {table_name}")

            # Xử lý theo mode
            if robot_mode == "astar":
                start = (robot.x, robot.y)
                goal = (kx, ky)
                if robot == self.robot1:
                    if hasattr(self, "astar1"):
                        self.global_path1 = self.astar1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "astar2"):
                        self.global_path2 = self.astar2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            elif robot_mode == "hybrid":
                start = (robot.x, robot.y)
                goal = (kx, ky)
                if robot == self.robot1:
                    if hasattr(self, "hybrid1"):
                        self.global_path1 = self.hybrid1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "hybrid2"):
                        self.global_path2 = self.hybrid2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            else:
                if robot == self.robot1:
                    self.global_path1 = None
                else:
                    self.global_path2 = None

            robot.set_goal(kx, ky)
            if robot == self.robot1:
                self.goal_marker.set_data([kx], [ky])
                self.goal_point_label.config(text=f"Goal: Kitchen ({kx:.1f}, {ky:.1f})")
                self.goal_status_label.config(
                    text=f"Going to kitchen for {table_name}", fg="Orange"
                )
            else:
                self.goal_marker2.set_data([kx], [ky])
                self.goal_point_label2.config(
                    text=f"Goal: Kitchen ({kx:.1f}, {ky:.1f})"
                )
                self.goal_status_label2.config(
                    text=f"Going to kitchen for {table_name}", fg="Orange"
                )

            robot.mode = "auto"
            self.serve_button.config(state="disabled")
            self.canvas.draw_idle()
            print(f"✅ {robot_name} going to kitchen for {table_name}!")

        except Exception as e:
            print(f"❌ Error in serve_table: {type(e).__name__}: {e}")
            import traceback

            traceback.print_exc()

    def _update_service_buttons(self):
        """Cập nhật trạng thái và text của các nút dựa trên serving_state của từng robot"""
        # Kiểm tra robot nào đang ở bếp (at_kitchen)
        robots_at_kitchen = []
        if self.serving_state1 == "at_kitchen":
            robots_at_kitchen.append("R1")
        if self.serving_state2 == "at_kitchen":
            robots_at_kitchen.append("R2")

        # Kiểm tra robot nào đang ở bàn (at_table)
        robots_at_table = []
        if self.serving_state1 == "at_table":
            robots_at_table.append(f"R1-{self.target_table1}")
        if self.serving_state2 == "at_table":
            robots_at_table.append(f"R2-{self.target_table2}")

        # Cập nhật nút Receive Food
        if robots_at_kitchen:
            self.receive_food_button.config(
                state="normal", text=f"Receive Food ({', '.join(robots_at_kitchen)})"
            )
        else:
            self.receive_food_button.config(state="disabled", text="Receive Food")

        # Cập nhật nút Confirm Delivery
        if robots_at_table:
            self.confirm_delivery_button.config(
                state="normal", text=f"Confirm ({', '.join(robots_at_table)})"
            )
        else:
            self.confirm_delivery_button.config(
                state="disabled", text="Confirm Delivery"
            )

        # Cập nhật nút Serve - chỉ bật khi có ít nhất 1 robot rảnh (idle)
        if self.serving_state1 == "idle" or self.serving_state2 == "idle":
            self.serve_button.config(state="normal")
        else:
            self.serve_button.config(state="disabled")

    def receive_food(self):
        """Xử lý khi nhấn nút Nhận món - Robot đi đến bàn"""
        print("🍔 Receive Food button pressed!")
        try:
            # Tìm robot đang ở trạng thái at_kitchen
            robot = None
            robot_name = ""
            table_name = ""
            table_pos = None

            if self.serving_state1 == "at_kitchen":
                robot = self.robot1
                robot_name = "Robot 1"
                table_name = self.target_table1
                table_pos = self.target_table_pos1
                self.serving_state1 = "going_to_table"
            elif self.serving_state2 == "at_kitchen":
                robot = self.robot2
                robot_name = "Robot 2"
                table_name = self.target_table2
                table_pos = self.target_table_pos2
                self.serving_state2 = "going_to_table"
            else:
                print("⚠️ No robot at kitchen!")
                return

            if table_pos is None:
                print("❌ No target table!")
                return

            x, y = table_pos
            robot_mode = (
                self.planning_mode1 if robot == self.robot1 else self.planning_mode2
            )

            print(f"✓ {robot_name} received food! Going to {table_name} at ({x}, {y})")

            # Xử lý theo mode
            if robot_mode == "astar":
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    if hasattr(self, "astar1"):
                        self.global_path1 = self.astar1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "astar2"):
                        self.global_path2 = self.astar2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            elif robot_mode == "hybrid":
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    if hasattr(self, "hybrid1"):
                        self.global_path1 = self.hybrid1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "hybrid2"):
                        self.global_path2 = self.hybrid2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            else:
                if robot == self.robot1:
                    self.global_path1 = None
                else:
                    self.global_path2 = None

            robot.set_goal(x, y)
            if robot == self.robot1:
                self.goal_marker.set_data([x], [y])
                self.goal_point_label.config(
                    text=f"Goal: {table_name} ({x:.1f}, {y:.1f})"
                )
                self.goal_status_label.config(
                    text=f"Delivering to {table_name}", fg="Orange"
                )
            else:
                self.goal_marker2.set_data([x], [y])
                self.goal_point_label2.config(
                    text=f"Goal: {table_name} ({x:.1f}, {y:.1f})"
                )
                self.goal_status_label2.config(
                    text=f"Delivering to {table_name}", fg="Orange"
                )

            robot.mode = "auto"
            self._update_service_buttons()
            self.canvas.draw_idle()

        except Exception as e:
            print(f"❌ Error in receive_food: {e}")
            import traceback

            traceback.print_exc()

    def confirm_delivery(self):
        """Xử lý khi nhấn nút Xác nhận giao đồ - Robot quay về vị trí ban đầu"""
        print("✅ Confirm Delivery button pressed!")
        try:
            # Tìm robot đang ở trạng thái at_table
            robot = None
            robot_name = ""
            initial_pos = None

            if self.serving_state1 == "at_table":
                robot = self.robot1
                robot_name = "Robot 1"
                initial_pos = self.initial_pos1
                self.serving_state1 = "returning"
            elif self.serving_state2 == "at_table":
                robot = self.robot2
                robot_name = "Robot 2"
                initial_pos = self.initial_pos2
                self.serving_state2 = "returning"
            else:
                print("⚠️ No robot at table!")
                return

            x, y = initial_pos
            robot_mode = (
                self.planning_mode1 if robot == self.robot1 else self.planning_mode2
            )

            print(f"✓ {robot_name} delivered! Returning to initial position ({x}, {y})")

            # Xử lý theo mode
            if robot_mode == "astar":
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    if hasattr(self, "astar1"):
                        self.global_path1 = self.astar1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "astar2"):
                        self.global_path2 = self.astar2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            elif robot_mode == "hybrid":
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    if hasattr(self, "hybrid1"):
                        self.global_path1 = self.hybrid1.plan(start, goal)
                        if self.global_path1 is not None:
                            self.astar_path_line1.set_data(
                                self.global_path1[:, 0], self.global_path1[:, 1]
                            )
                            self.current_waypoint_idx1 = 0
                else:
                    if hasattr(self, "hybrid2"):
                        self.global_path2 = self.hybrid2.plan(start, goal)
                        if self.global_path2 is not None:
                            self.astar_path_line2.set_data(
                                self.global_path2[:, 0], self.global_path2[:, 1]
                            )
                            self.current_waypoint_idx2 = 0
            else:
                if robot == self.robot1:
                    self.global_path1 = None
                else:
                    self.global_path2 = None

            robot.set_goal(x, y)
            if robot == self.robot1:
                self.goal_marker.set_data([x], [y])
                self.goal_point_label.config(text=f"Goal: Initial ({x:.1f}, {y:.1f})")
                self.goal_status_label.config(text="Returning to start", fg="blue")
            else:
                self.goal_marker2.set_data([x], [y])
                self.goal_point_label2.config(text=f"Goal: Initial ({x:.1f}, {y:.1f})")
                self.goal_status_label2.config(text="Returning to start", fg="blue")

            robot.mode = "auto"
            self._update_service_buttons()
            self.canvas.draw_idle()

        except Exception as e:
            print(f"❌ Error in confirm_delivery: {e}")
            import traceback

            traceback.print_exc()

    def onclick(self, event):
        """Click right mouse to set goal or add waypoint"""
        if event.inaxes == self.ax:
            x, y = event.xdata, event.ydata

            # Nếu đang ở chế độ thêm waypoint
            if self.add_waypoint_mode:
                self.add_waypoint(x, y)
                return

            # Lấy robot theo radio button
            selected = (
                self.selected_goal_robot.get()
                if hasattr(self, "selected_goal_robot")
                else "robot1"
            )
            if selected == "robot1":
                robot = self.robot1
                robot_name = "Robot 1"
            else:
                robot = self.robot2
                robot_name = "Robot 2"

            self.last_requested_robot = robot

            robot_mode = (
                self.planning_mode1 if robot == self.robot1 else self.planning_mode2
            )

            # Xử lý theo mode
            if robot_mode == "astar":
                print(
                    f"{robot_name} - Goal set to: ({x:.2f}, {y:.2f}) - Mode: A* thuần"
                )
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    path = self.astar1.plan(start, goal)
                    self.global_path1 = path
                    if self.global_path1 is not None:
                        print(
                            f"A* find the way with {len(self.global_path1)} waypoints"
                        )
                        self.astar_path_line1.set_data(
                            self.global_path1[:, 0], self.global_path1[:, 1]
                        )
                        self.current_waypoint_idx1 = 0
                    else:
                        print("A* not find the way!")
                        self.astar_path_line1.set_data([], [])
                else:
                    path = self.astar2.plan(start, goal)
                    self.global_path2 = path
                    if self.global_path2 is not None:
                        print(
                            f"A* find the way with {len(self.global_path2)} waypoints"
                        )
                        self.astar_path_line2.set_data(
                            self.global_path2[:, 0], self.global_path2[:, 1]
                        )
                        self.current_waypoint_idx2 = 0
                    else:
                        print("A* not find the way!")
                        self.astar_path_line2.set_data([], [])
            elif robot_mode == "hybrid":
                print(f"{robot_name} - Goal set to: ({x:.2f}, {y:.2f}) - Mode: Hybrid")
                start = (robot.x, robot.y)
                goal = (x, y)
                if robot == self.robot1:
                    path = self.hybrid1.plan(start, goal)
                    self.global_path1 = path
                    if self.global_path1 is not None:
                        print(
                            f"A* find the way with {len(self.global_path1)} waypoints"
                        )
                        self.astar_path_line1.set_data(
                            self.global_path1[:, 0], self.global_path1[:, 1]
                        )
                        self.current_waypoint_idx1 = 0
                    else:
                        print("A* not find the way!")
                        self.astar_path_line1.set_data([], [])
                else:
                    path = self.hybrid2.plan(start, goal)
                    self.global_path2 = path
                    if self.global_path2 is not None:
                        print(
                            f"A* find the way with {len(self.global_path2)} waypoints"
                        )
                        self.astar_path_line2.set_data(
                            self.global_path2[:, 0], self.global_path2[:, 1]
                        )
                        self.current_waypoint_idx2 = 0
                    else:
                        print("A* not find the way!")
                        self.astar_path_line2.set_data([], [])
            else:
                print(
                    f"{robot_name} - Goal set to: ({x:.2f}, {y:.2f}) - Mode: DWA thuần"
                )
                if robot == self.robot1:
                    self.global_path1 = None
                else:
                    self.global_path2 = None

            # Nếu dùng A*/Hybrid mà không tìm được path thì không cho robot chạy auto
            if robot_mode in ("astar", "hybrid"):
                gp = self.global_path1 if robot == self.robot1 else self.global_path2
                if gp is None or len(gp) == 0:
                    print(
                        "❌ Không có đường đi (global path = None). Dừng robot, không chuyển sang auto."
                    )
                    robot.stop()
                    robot.mode = "control"
                    if robot == self.robot1:
                        self.goal_status_label.config(text="Status: No path", fg="red")
                    else:
                        self.goal_status_label2.config(text="Status: No path", fg="red")
                    self.canvas.draw_idle()
                    return

            robot.set_goal(x, y)

            # Sử dụng đúng marker cho từng robot
            if robot == self.robot1:
                self.goal_marker.set_data([x], [y])
            else:
                self.goal_marker2.set_data([x], [y])

            robot.mode = "auto"

            # Cập nhật goal label của robot tương ứng
            if robot == self.robot1:
                self.goal_point_label.config(text=f"Goal: ({x:.2f}, {y:.2f})")
                self.goal_status_label.config(text=f"Moving", fg="Orange")
            else:
                self.goal_point_label2.config(text=f"Goal: ({x:.2f}, {y:.2f})")
                self.goal_status_label2.config(text=f"Moving", fg="Orange")

            self.canvas.draw_idle()

    def _build_person_obstacles(self):
        """Return an obstacle list for Person objects:
        - Treat yellow tables (label startswith 'B') as obstacles for people
        - Add both robots as dynamic obstacles so people avoid robots
        """
        obstacles_for_people = []
        for obs in self.obstacles.obstacles:
            # shallow copy so we don't mutate global obstacle flags
            o = dict(obs)
            label = o.get("label", None)
            # Tables are stored as circles with labels 'B1'.., originally obs=False
            if isinstance(label, str) and label.startswith("B"):
                o["obs"] = True
            obstacles_for_people.append(o)

        # Add robots as dynamic circular obstacles (people should avoid cars)
        r1 = {
            "shape": patches.Circle(
                (self.robot1.x, self.robot1.y),
                max(self.robot1.robot_length, self.robot1.robot_width) / 2 + 0.7,
            ),
            "type": "circle",
            "obs": True,
            "label": None,
        }
        r2 = {
            "shape": patches.Circle(
                (self.robot2.x, self.robot2.y),
                max(self.robot2.robot_length, self.robot2.robot_width) / 2 + 0.7,
            ),
            "type": "circle",
            "obs": True,
            "label": None,
        }
        obstacles_for_people.append(r1)
        obstacles_for_people.append(r2)
        return obstacles_for_people

    def _maybe_pause_person(self, ps, dt):
        """Handle stand-still / pause logic for a person without modifying Person.py."""
        # store pause time on the object (safe in Python)
        if not hasattr(ps, "_pause_remaining"):
            ps._pause_remaining = 0.0

        if ps._pause_remaining > 0.0:
            ps._pause_remaining = max(0.0, ps._pause_remaining - dt)
            return True  # paused -> do not move this tick

        # maybe start a pause
        if np.random.rand() < self.person_pause_prob:
            lo, hi = self.person_pause_time_range
            ps._pause_remaining = float(np.random.uniform(lo, hi))
            return True

        return False

    def update(self, frame):
        # Cập nhật danh sách obstacles cho mỗi Person (bao gồm cả Person khác)
        for ps in self.persons:
            obs_people = self._build_person_obstacles()
            ps.set_obstacles(obs_people)
            # stand still or move
            if not self._maybe_pause_person(ps, self.robot1.dt):
                ps.move(self.robot1.dt)

        # Tạo vật cản tạm thời cho robot để 2 robot né nhau
        # Robot 1 thấy Robot 2 như vật cản
        robot2_obstacle = {
            "shape": patches.Circle(
                (self.robot2.x, self.robot2.y),
                max(self.robot2.robot_length, self.robot2.robot_width) / 2 + 0.5,
            ),
            "type": "circle",
            "obs": True,
            "label": None,
        }

        # Robot 2 thấy Robot 1 như vật cản
        robot1_obstacle = {
            "shape": patches.Circle(
                (self.robot1.x, self.robot1.y),
                max(self.robot1.robot_length, self.robot1.robot_width) / 2 + 0.5,
            ),
            "type": "circle",
            "obs": True,
            "label": None,
        }

        # Scan cho robot 1 (bao gồm robot 2 như vật cản)
        obstacles_with_robot2 = self.obstacles.obstacles + [robot2_obstacle]
        _, _ = self.lidar.scan(
            self.robot1.x, self.robot1.y, self.robot1.theta, obstacles_with_robot2
        )

        # Scan cho robot 2 (bao gồm robot 1 như vật cản)
        obstacles_with_robot1 = self.obstacles.obstacles + [robot1_obstacle]
        _, _ = self.lidar2.scan(
            self.robot2.x, self.robot2.y, self.robot2.theta, obstacles_with_robot1
        )

        # Mode theo từng robot (đã tách riêng)
        mode1 = getattr(self, "planning_mode1", "dwa")
        mode2 = getattr(self, "planning_mode2", "dwa")

        # Cập nhật path lines
        self.path_line.set_data(self.robot1.path_x, self.robot1.path_y)
        self.path_line2.set_data(self.robot2.path_x, self.robot2.path_y)

        # Cập nhật trạng thái robots
        if self.robot1.mode == "auto":
            self.robot1_status_label.config(text="Robot 1: Busy", fg="red")
        else:
            self.robot1_status_label.config(text="Robot 1: Free", fg="green")

        if self.robot2.mode == "auto":
            self.robot2_status_label.config(text="Robot 2: Busy", fg="red")
        else:
            self.robot2_status_label.config(text="Robot 2: Free", fg="green")

        # Xử lý robot 1
        if self.robot1.mode == "auto":
            if self.robot1.x_goal is not None and self.robot1.y_goal is not None:
                dist_to_goal = np.hypot(
                    self.robot1.x_goal - self.robot1.x,
                    self.robot1.y_goal - self.robot1.y,
                )
                if dist_to_goal < 0.5:
                    self.robot1.stop()
                    self.robot1.mode = "control"
                    self.astar_path_line1.set_data([], [])
                    self.global_path1 = None

                    # Xử lý theo trạng thái phục vụ
                    if self.serving_state1 == "going_to_kitchen":
                        self.serving_state1 = "at_kitchen"
                        self._update_service_buttons()
                        self.goal_status_label.config(
                            text="At kitchen - Press 'Receive Food'", fg="green"
                        )
                        print("Robot 1 at kitchen! Press 'Receive Food'")
                    elif self.serving_state1 == "going_to_table":
                        self.serving_state1 = "at_table"
                        self._update_service_buttons()
                        self.goal_status_label.config(
                            text=f"At {self.target_table1} - Press 'Confirm'",
                            fg="green",
                        )
                        print(
                            f"Robot 1 at {self.target_table1}! Press 'Confirm Delivery'"
                        )
                    elif self.serving_state1 == "returning":
                        self.serving_state1 = "idle"
                        self.target_table1 = None
                        self.target_table_pos1 = None
                        self._update_service_buttons()
                        self.goal_status_label.config(
                            text="Service completed!", fg="green"
                        )
                        print("Robot 1 completed service! Back to initial position.")
                    else:
                        self.goal_status_label.config(
                            text="Status: Reached", fg="green"
                        )
                        print("Reached goal!")
                else:
                    local_goal = (self.robot2.x_goal, self.robot2.y_goal)
                    if (
                        mode1 == "astar"
                        and self.global_path1 is not None
                        and len(self.global_path1) > 0
                    ):
                        # Mode A* thuần - dùng PureAstarPlanner
                        v_l, v_r, status = self.astar1.step()
                        if status == "waiting":
                            self.robot1.stop()
                            self.goal_status_label.config(
                                text="Status: A* - Waiting for obstacle", fg="red"
                            )
                        elif status == "moving":
                            self.robot1.set_angular_verlocity(v_l, v_r)
                            self.goal_status_label.config(
                                text="Status: Arriving (A*)", fg="Orange"
                            )
                        elif status == "reached":
                            self.robot1.stop()
                            self.goal_status_label.config(
                                text="Status: Reached", fg="green"
                            )
                            self.astar_path_line1.set_data([], [])
                            self.global_path1 = None
                        else:
                            self.robot1.stop()
                            self.goal_status_label.config(
                                text="Status: No way!", fg="red"
                            )
                    elif (
                        mode1 == "hybrid"
                        and self.global_path1 is not None
                        and len(self.global_path1) > 0
                    ):
                        v_l, v_r = self.hybrid1.step()
                        if v_l is not None and v_r is not None:
                            self.robot1.set_angular_verlocity(v_l, v_r)
                            self.goal_status_label.config(
                                text="Status: Moving (Hybrid)", fg="Orange"
                            )
                        else:
                            self.robot1.stop()
                            self.goal_status_label.config(
                                text="Status: No way!", fg="red"
                            )
                    else:
                        # DWA thực sự: dùng DWA_Planner (mặc định)
                        v_l, v_r = self.dwa.plan(
                            (self.robot1.x_goal, self.robot1.y_goal)
                        )
                        self.robot1.set_angular_verlocity(v_l, v_r)
                        self.goal_status_label.config(
                            text="Status: Moving (DWA)", fg="Orange"
                        )

        # Xử lý robot 2
        if self.robot2.mode == "auto":
            if self.robot2.x_goal is not None and self.robot2.y_goal is not None:
                dist_to_goal = np.hypot(
                    self.robot2.x_goal - self.robot2.x,
                    self.robot2.y_goal - self.robot2.y,
                )

                if dist_to_goal < 0.5:
                    self.robot2.stop()
                    self.robot2.mode = "control"
                    self.astar_path_line2.set_data([], [])
                    self.global_path2 = None

                    # Xử lý theo trạng thái phục vụ
                    if self.serving_state2 == "going_to_kitchen":
                        self.serving_state2 = "at_kitchen"
                        self._update_service_buttons()
                        self.goal_status_label2.config(
                            text="At kitchen - Press 'Receive Food'", fg="green"
                        )
                        print("Robot 2 at kitchen! Press 'Receive Food'")
                    elif self.serving_state2 == "going_to_table":
                        self.serving_state2 = "at_table"
                        self._update_service_buttons()
                        self.goal_status_label2.config(
                            text=f"At {self.target_table2} - Press 'Confirm'",
                            fg="green",
                        )
                        print(
                            f"Robot 2 at {self.target_table2}! Press 'Confirm Delivery'"
                        )
                    elif self.serving_state2 == "returning":
                        self.serving_state2 = "idle"
                        self.target_table2 = None
                        self.target_table_pos2 = None
                        self._update_service_buttons()
                        self.goal_status_label2.config(
                            text="Service completed!", fg="green"
                        )
                        print("Robot 2 completed service! Back to initial position.")
                    else:
                        self.goal_status_label2.config(
                            text="Status: Reached", fg="green"
                        )
                        print("Robot 2 reached the goal!")
                else:
                    local_goal = (self.robot2.x_goal, self.robot2.y_goal)
                    if (
                        mode2 == "astar"
                        and self.global_path2 is not None
                        and len(self.global_path2) > 0
                    ):
                        v_l, v_r, status = self.astar2.step()
                        if status == "waiting":
                            self.robot2.stop()
                            self.goal_status_label2.config(
                                text="Status: A* - Waiting for obstacle", fg="red"
                            )
                        elif status == "moving":
                            self.robot2.set_angular_verlocity(v_l, v_r)
                            self.goal_status_label2.config(
                                text="Status: Moving (A*)", fg="Orange"
                            )
                        elif status == "reached":
                            self.robot2.stop()
                            self.goal_status_label2.config(
                                text="Status: Reached", fg="green"
                            )
                            self.astar_path_line2.set_data([], [])
                            self.global_path2 = None
                        else:
                            self.robot2.stop()
                            self.goal_status_label2.config(
                                text="Status: No way!", fg="red"
                            )
                    elif (
                        mode2 == "hybrid"
                        and self.global_path2 is not None
                        and len(self.global_path2) > 0
                    ):
                        v_l, v_r = self.hybrid2.step()
                        if v_l is not None and v_r is not None:
                            self.robot2.set_angular_verlocity(v_l, v_r)
                            self.goal_status_label2.config(
                                text="Status: Moving (Hybrid)", fg="Orange"
                            )
                        else:
                            self.robot2.stop()
                            self.goal_status_label2.config(
                                text="Status: No way!", fg="red"
                            )
                    else:
                        # DWA thực sự: dùng DWA_Planner (mặc định)
                        v_l, v_r = self.dwa2.plan(
                            (self.robot2.x_goal, self.robot2.y_goal)
                        )
                        self.robot2.set_angular_verlocity(v_l, v_r)
                        self.goal_status_label2.config(
                            text="Status: Moving (DWA)", fg="Orange"
                        )

        # Xử lý sequence waypoints
        if self.running_sequence and self.sequence_robot:
            if self.sequence_robot.mode == "control":  # Đã đến waypoint hiện tại
                self.current_seq_idx += 1
                if self.current_seq_idx < len(self.waypoints):
                    # Đi đến waypoint tiếp theo
                    x, y = self.waypoints[self.current_seq_idx]

                    # Lấy mode của robot đang chạy sequence
                    robot_mode = (
                        self.planning_mode1
                        if self.sequence_robot == self.robot1
                        else self.planning_mode2
                    )

                    # Thiết lập đường đi theo thuật toán đã chọn cho waypoint tiếp theo
                    self._setup_sequence_path_for_waypoint(
                        self.sequence_robot, x, y, robot_mode
                    )

                    self.sequence_robot.set_goal(x, y)
                    self.sequence_robot.mode = "auto"

                    # Sử dụng đúng marker cho từng robot
                    if self.sequence_robot == self.robot1:
                        self.goal_marker.set_data([x], [y])
                    else:
                        self.goal_marker2.set_data([x], [y])

                    # Cập nhật goal label cho robot đang chạy sequence
                    if self.sequence_robot == self.robot1:
                        self.goal_point_label.config(
                            text=f"WP {self.current_seq_idx}: ({x:.1f}, {y:.1f})"
                        )
                        self.goal_status_label.config(
                            text=f"Status: Running sequence ({robot_mode.upper()})",
                            fg="Orange",
                        )
                    else:
                        self.goal_point_label2.config(
                            text=f"WP {self.current_seq_idx}: ({x:.1f}, {y:.1f})"
                        )
                        self.goal_status_label2.config(
                            text=f"Status: Running sequence ({robot_mode.upper()})",
                            fg="Orange",
                        )

                    print(
                        f"Đang đi đến waypoint {self.current_seq_idx}: ({x:.1f}, {y:.1f}) - Mode: {robot_mode.upper()}"
                    )

                    # Cập nhật màu waypoints khi robot đã đi qua
                    self.update_waypoints_display()
                else:
                    # Đã hoàn thành chuỗi
                    print("waypoints sequence completed!")
                    self.stop_sequence()

        self.robot1.update_position()
        self.robot1.update_pose(self.ax)
        self.robot2.update_position()
        self.robot2.update_pose(self.ax)

        # Cập nhật màu lidar triangle dựa trên khoảng cách (max_distance = lidar.max_dis = 5.0)
        self.robot1.update_lidar_color(
            self.lidar.min_distance, max_distance=self.lidar.max_dis
        )
        self.robot2.update_lidar_color(
            self.lidar2.min_distance, max_distance=self.lidar2.max_dis
        )

        # Cập nhật status Robot 1
        self.pos_label.config(text=f"Pos: ({self.robot1.x:.2f}, {self.robot1.y:.2f})")
        self.theta_label.config(text=f"Angle: {self.robot1.theta * 180 / 3.1416:.2f}°")
        self.vel_label.config(text=f"V: {self.robot1.v:.2f} m/s")
        self.omega_label.config(text=f"ω: {self.robot1.omega:.2f} rad/s")
        self.obs_detect_label.config(text=f"Obs: {self.lidar.min_distance:.2f} m")

        # Cảnh báo Robot 1
        if self.lidar.min_distance < self.robot1.safe_distance:
            self.warrning_label.config(text="DANGER!", fg="red")
            # Chỉ dừng robot nếu đang ở chế độ control (điều khiển tay)
            # Nếu đang auto, để DWA recovery xử lý
            if self.robot1.mode == "control":
                self.robot1.stop()
        elif self.lidar.min_distance < 2.0:
            self.warrning_label.config(text="Warning", fg="orange")
        else:
            self.warrning_label.config(text="Safe", fg="green")

        self.mode_label.config(text=f"Mode: {self.robot1.mode}")

        # Cập nhật distance to goal Robot 1
        if self.robot1.x_goal is not None and self.robot1.y_goal is not None:
            dist = np.hypot(
                self.robot1.x_goal - self.robot1.x, self.robot1.y_goal - self.robot1.y
            )
            self.dist_to_goal_label.config(text=f"Distance to Goal: {dist:.2f} m")
        else:
            self.dist_to_goal_label.config(text="Distance to Goal: N/A")

        # Cập nhật status Robot 2
        self.pos_label2.config(text=f"Pos: ({self.robot2.x:.2f}, {self.robot2.y:.2f})")
        self.theta_label2.config(text=f"Angle: {self.robot2.theta * 180 / 3.1416:.2f}°")
        self.vel_label2.config(text=f"V: {self.robot2.v:.2f} m/s")
        self.omega_label2.config(text=f"ω: {self.robot2.omega:.2f} rad/s")
        self.obs_detect_label2.config(text=f"Obs: {self.lidar2.min_distance:.2f} m")

        # Cảnh báo Robot 2
        if self.lidar2.min_distance < self.robot2.safe_distance:
            self.warrning_label2.config(text="DANGER!", fg="red")
            # Chỉ dừng robot nếu đang ở chế độ control (điều khiển tay)
            # Nếu đang auto, để DWA recovery xử lý
            if self.robot2.mode == "control":
                self.robot2.stop()
        elif self.lidar2.min_distance < 2.0:
            self.warrning_label2.config(text="Warning", fg="orange")
        else:
            self.warrning_label2.config(text="Safe", fg="green")

        self.mode_label2.config(text=f"Mode: {self.robot2.mode}")

        # Cập nhật distance to goal Robot 2
        if self.robot2.x_goal is not None and self.robot2.y_goal is not None:
            dist = np.hypot(
                self.robot2.x_goal - self.robot2.x, self.robot2.y_goal - self.robot2.y
            )
            self.dist_to_goal_label2.config(text=f"Distance to Goal: {dist:.2f} m")
        else:
            self.dist_to_goal_label2.config(text="Distance to Goal: N/A")

        # Cập nhật Lidar scan points với gradient màu (đỏ = gần, xanh = xa)
        # Cập nhật Lidar scan points
        if self.lidar.scan_points is not None and len(self.lidar.scan_points) > 0:
            # Tính khoảng cách từ robot đến mỗi điểm scan
            distances = np.hypot(
                self.lidar.scan_points[:, 0] - self.robot1.x,
                self.lidar.scan_points[:, 1] - self.robot1.y,
            )
            self.lidar_scan_points.set_offsets(self.lidar.scan_points)
            self.lidar_scan_points.set_array(distances)

        if self.lidar2.scan_points is not None and len(self.lidar2.scan_points) > 0:
            # Tính khoảng cách từ robot2 đến mỗi điểm scan
            distances2 = np.hypot(
                self.lidar2.scan_points[:, 0] - self.robot2.x,
                self.lidar2.scan_points[:, 1] - self.robot2.y,
            )
            self.lidar2_scan_points.set_offsets(self.lidar2.scan_points)
            self.lidar2_scan_points.set_array(distances2)

        self.canvas.draw_idle()

    def run(self):
        self.root.mainloop()
