import math

CENTER_BEAM = 44

class Driver:
    FOV_BEAMS = 30
    BUBBLE_RADIUS = 5
    ACCEL_KP = 0.5
    BRAKE_KP = 1.0
    STEER_GAIN = 0.5
    WALL_THRESHOLD = 0.5  # metres — start pushing away when wall is closer than this
    WALL_KP = 0.2          # correction strength per metre inside threshold
    WALL_SPEED_BOOST = 1.3 # speed multiplier when hugging a wall
    GAP_HISTORY = 8        # frames of gap position to track for corner detection
    CORNER_GAIN = 0.05      # steering correction per beam of gap shift

    def __init__(self):
        self.prev_beams = [1.0] * (self.FOV_BEAMS * 2)
        self.gap_history = []

    def process_lidar(self, ranges, state):
        acceleration = self._set_speed(state, self._target_speed(ranges))
        steering_angle = self._follow_gap(ranges)
        steering_angle = self._wall_avoidance(ranges, steering_angle)
        steering_angle = max(-0.5, min(0.5, steering_angle))
        return acceleration, steering_angle

    def _follow_gap(self, ranges):
        # Slice forward arc
        lo = CENTER_BEAM - self.FOV_BEAMS
        hi = CENTER_BEAM + self.FOV_BEAMS
        working = list(ranges[lo:hi])

        # Replace out-of-range values with previous valid readings
        for i, d in enumerate(working):
            if d <= 0 or d > 20:
                working[i] = self.prev_beams[i]
            else:
                self.prev_beams[i] = d

        # Safety bubble: zero out beams around closest obstacle
        min_idx = working.index(min(working))
        bubble_lo = max(0, min_idx - self.BUBBLE_RADIUS)
        bubble_hi = min(len(working), min_idx + self.BUBBLE_RADIUS + 1)
        for i in range(bubble_lo, bubble_hi):
            working[i] = 0.0

        # Find longest contiguous gap of non-zero beams
        best_start, best_end = 0, 0
        cur_start = None
        for i, d in enumerate(working):
            if d > 0:
                if cur_start is None:
                    cur_start = i
            else:
                if cur_start is not None:
                    if (i - cur_start) > (best_end - best_start):
                        best_start, best_end = cur_start, i
                    cur_start = None
        if cur_start is not None:
            if (len(working) - cur_start) > (best_end - best_start):
                best_start, best_end = cur_start, len(working)

        # Best point: maximum distance within the gap
        if best_end > best_start:
            gap = working[best_start:best_end]
            best_idx = best_start + gap.index(max(gap))
        else:
            best_idx = self.FOV_BEAMS  # center

        # Track gap position history for corner anticipation
        self.gap_history.append(best_idx)
        if len(self.gap_history) > self.GAP_HISTORY:
            self.gap_history.pop(0)

        # Steering: deviation from center of the slice
        error = best_idx - (self.FOV_BEAMS - 0.5)
        steering = error * self.STEER_GAIN * (4.0 / 90.0)

        # Corner anticipation: if the gap has been shifting consistently in one
        # direction, the car is entering a corner — steer toward the outside early
        if len(self.gap_history) == self.GAP_HISTORY:
            trend = self.gap_history[-1] - self.gap_history[0]
            steering -= trend * self.CORNER_GAIN

        return steering

    def _wall_avoidance(self, ranges, steering):
        # Beams at ~88° to each side (22 beams × 4°/beam from forward)
        left_dist = ranges[CENTER_BEAM + 22]   # left wall
        right_dist = ranges[CENTER_BEAM - 22]  # right wall

        correction = 0.0
        if 0 < left_dist < self.WALL_THRESHOLD:
            correction -= self.WALL_KP * (self.WALL_THRESHOLD - left_dist)
        if 0 < right_dist < self.WALL_THRESHOLD:
            correction += self.WALL_KP * (self.WALL_THRESHOLD - right_dist)

        return steering + correction

    SPEED_FOV = 15  # ±15 beams = ±60° cone for speed decisions

    def _target_speed(self, ranges):
        lo = CENTER_BEAM - self.SPEED_FOV
        hi = CENTER_BEAM + self.SPEED_FOV

        best_dist = 0.0
        best_local_idx = self.SPEED_FOV  # default: straight ahead

        for i, d in enumerate(ranges[lo:hi]):
            if 0 < d <= 20 and d > best_dist:
                best_dist = d
                best_local_idx = i

        if best_dist == 0.0:
            return 1.0

        # Angle of the furthest beam relative to forward (positive = left)
        deg_per_beam = 360.0 / len(ranges)
        angle_off = math.radians((best_local_idx - self.SPEED_FOV) * deg_per_beam)

        # Project distance along the forward axis: far + aligned = fast, misaligned = slow
        forward_dist = best_dist * max(0.3, math.cos(angle_off))
        gap_speed = math.pow(forward_dist * 1, 1.35)

        # Boost speed when hugging a wall — the car is on a good line
        left_dist = ranges[CENTER_BEAM + 22]
        right_dist = ranges[CENTER_BEAM - 22]
        if (0 < left_dist < self.WALL_THRESHOLD) or (0 < right_dist < self.WALL_THRESHOLD):
            gap_speed *= self.WALL_SPEED_BOOST

        # Hard limiter: only kicks in when something is < 3 m straight ahead
        ahead_dist = ranges[CENTER_BEAM]
        if 0 < ahead_dist < 3.0:
            ahead_speed = math.pow(ahead_dist * 40, 1)
            return min(gap_speed, ahead_speed)

        return gap_speed

    def _set_speed(self, state, target_speed):
        vx, vy = state.velocity[0], state.velocity[1]
        speed = math.cos(state.yaw) * vx + math.sin(state.yaw) * vy
        error = target_speed - speed
        if error < 0:
            return self.BRAKE_KP * error
        else:
            return self.ACCEL_KP * error
