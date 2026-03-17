import math

import matplotlib.pyplot as plt


class Driver:
    LIDAR_RANGE_START = 5
    LIDAR_RANGE_END = 40
    SAFETY_BUBBLE_RADIUS = 3
    MAX_SPEED = 4.0
    MIN_SPEED = 1.0
    STEER_GAIN = 5

    # mapping / viz
    GRID_RES = 0.05
    MAP_ACCUM_INTERVAL = 5
    MAP_RAY_STEP = 3
    MAX_RAY_DISTANCE = 5
    MIN_RAY_DISTANCE = 0.1
    PLOT_INTERVAL = 1000
    MAX_RANGE_FOR_MAP = 30.0
    LIDAR_ACCEL_LIMIT = 0.00000000005

    def __init__(self):
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.last_pos_x = 0.0
        self.last_pos_y = 0.0
        self.last_speed = 0.0
        self.last_time = None
        self.wall_points = set()
        self.trajectory = []
        self.fig = None
        self.ax = None
        self.frame_count = 0
        self._dt_factor = None

    def _update_dead_reckoning(self, state):
        # state.time is steps/timestep (bug), so we derive real dt from
        # the raw difference. on first pair of frames we compute the
        # conversion factor, then reuse it.
        if self.last_time is not None:
            raw_dt = state.time - self.last_time
            if raw_dt > 0:
                if self._dt_factor is None:
                    self._dt_factor = 1.0 / (raw_dt * raw_dt)
                real_dt = raw_dt * self._dt_factor
                self.last_pos_x = self.pos_x
                self.last_pos_y = self.pos_y
                self.pos_x += state.velocity[0] * real_dt
                self.pos_y += state.velocity[1] * real_dt
        self.last_time = state.time

    def _accumulate_walls(self, ranges, state):
        n = len(ranges)
        deg_per_ray = 360.0 / n
        res = self.GRID_RES
        yaw = state.yaw
        px, py = self.pos_x, self.pos_y

        for j in range(0, n, self.MAP_RAY_STEP):
            r = ranges[j]
            if r <= 0 or r > self.MAX_RANGE_FOR_MAP:
                continue
            local_angle = math.radians(j * deg_per_ray - 180)
            world_angle = yaw + local_angle
            hx = px + r * math.cos(world_angle)
            hy = py + r * math.sin(world_angle)
            gx = round(hx / res) * res
            gy = round(hy / res) * res
            self.wall_points.add((gx, gy))

    def _update_plot(self, state):
        if self.fig is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 8))
            self.fig.canvas.manager.set_window_title('Dead-Reckoning Map')

        ax = self.ax
        ax.clear()

        if self.wall_points:
            wx = [p[0] for p in self.wall_points]
            wy = [p[1] for p in self.wall_points]
            ax.scatter(wx, wy, s=0.3, c='gray', marker='.', linewidths=0)

        if len(self.trajectory) > 1:
            tx = [p[0] for p in self.trajectory]
            ty = [p[1] for p in self.trajectory]
            ax.plot(tx, ty, 'b-', linewidth=0.8)

        arrow_len = 1.0
        dx = arrow_len * math.cos(state.yaw)
        dy = arrow_len * math.sin(state.yaw)
        ax.arrow(self.pos_x, self.pos_y, dx, dy,
                 head_width=0.3, head_length=0.2, fc='red', ec='red')

        ax.set_aspect('equal', adjustable='datalim')
        ax.set_title(f'Wall points: {len(self.wall_points)}  |  '
                     f'Pos: ({self.pos_x:.1f}, {self.pos_y:.1f})')
        ax.grid(True, alpha=0.3)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def process_lidar(self, ranges, state):
        self.frame_count += 1

        self._update_dead_reckoning(state)

        if self.frame_count % self.MAP_ACCUM_INTERVAL == 0:
            self._accumulate_walls(ranges, state)

        if self.frame_count % 10 == 0:
            self.trajectory.append((self.pos_x, self.pos_y))

        if self.frame_count % self.PLOT_INTERVAL == 0:
            self._update_plot(state) #comment out for stability

        # follow-the-gap
        front_ranges = list(ranges[self.LIDAR_RANGE_START:self.LIDAR_RANGE_END])
        n = len(front_ranges)

        # safety bubble around closest obstacle
        min_dist = float('inf')
        min_idx = 0
        for i, d in enumerate(front_ranges):
            if d < min_dist:
                min_dist = d
                min_idx = i

        bubble_start = max(0, min_idx - self.SAFETY_BUBBLE_RADIUS)
        bubble_end = min(n, min_idx + self.SAFETY_BUBBLE_RADIUS + 1)
        for i in range(bubble_start, bubble_end):
            front_ranges[i] = 0.0

        # longest contiguous gap
        longest_start = 0
        longest_len = 0
        cur_start = 0
        cur_len = 0
        for i, d in enumerate(front_ranges):
            if d > 0:
                if cur_len == 0:
                    cur_start = i
                cur_len += 1
                if cur_len > longest_len:
                    longest_start = cur_start
                    longest_len = cur_len
            else:
                cur_len = 0

        # furthest point in the gap
        best_idx = longest_start
        best_dist = 0.0
        for i in range(longest_start, longest_start + longest_len):
            if front_ranges[i] > best_dist:
                best_dist = front_ranges[i]
                best_idx = i

        # proportional steering
        center = (n - 1) / 2.0
        error = (center - best_idx) / center
        steering_angle = self.STEER_GAIN * error

        # slow down near obstacles or narrow gaps
        gap_ratio = longest_len / n
        dist_factor = min(min_dist / 3.0, 1.0)
        speed = self.MIN_SPEED + (self.MAX_SPEED - self.MIN_SPEED) * gap_ratio * dist_factor

        return speed, steering_angle
