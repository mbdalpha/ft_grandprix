import math

CENTER_BEAM = 44
steering_angle = 0.0

class Driver:
    ACCEL_KP = 0.25
    BRAKE_KP = 20.00

    def __init__(self):
        self.prev_error = 0
        self.integral = 0
        self.prev_forward_beams = [0, 0]

    def process_lidar(self, ranges, state):
        # much info gracefully taken from: https://roboracer.ai/learn

        global steering_angle
        target_speed = self._calculate_speed_for_distance_available(ranges)
        acceleration = self._set_speed(state, target_speed)
        #print(state.velocity[0])

        #steering_angle = self._maintain_distance_from_wall(ranges, 0.5, 20)
        error = self._determine_angle_error(ranges)
        steering_angle = self._determine_steering_power(error)
        if steering_angle > 0.5:
            steering_angle = 0.5
        elif steering_angle < -0.5:
            steering_angle = -0.5

        return acceleration, steering_angle
    


    def _calculate_speed_for_distance_available(self, ranges):
        forward_beams = ranges[CENTER_BEAM-1:CENTER_BEAM+1]
        i = 0
        beam_sum = 0
        for j, d in enumerate(forward_beams):
            i += 1
            if d < 0 or d > 20:
                d = self.prev_forward_beams[j]
            else:
                self.prev_forward_beams[j] = d
            beam_sum += d
        distance_to_wall = beam_sum/i
        return math.pow(distance_to_wall*22, 0.70)

    def _set_speed(self, state, target_speed):
        vx, vy = state.velocity[0], state.velocity[1]
        speed = math.cos(state.yaw) * vx + math.sin(state.yaw) * vy
        error = target_speed - speed
        if error < 0:
            return self.BRAKE_KP * error
        else:
            return self.ACCEL_KP * error
        
    def _determine_closest_beam(self, ranges):
        n = len(ranges)
        shortest_beam = 0
        shortest_beam_length = 20
        for i in range(n):
            if ranges[i]<shortest_beam_length:
                shortest_beam = i
                shortest_beam_length = ranges[i]
        return shortest_beam
    
    def _determine_angle_error(self, ranges):
        left_beam = CENTER_BEAM + 10
        right_beam = CENTER_BEAM - 10
        track_width = ranges[left_beam] + ranges[right_beam]
        # goals are y = 0 (on centerline), and L(sin(theta)) = 0 (keep parallel to walls)
        # e(t) = -(y + Lsin(theta))

        # positive y = car is right of center, negative y = left of center
        y = ranges[left_beam] - track_width/2
        theta = self._determine_angle_relative_to_walls(ranges)
        L = 1

        return -(y + L * math.sin(theta))
    
    def _determine_steering_power(self, error):
        Kp = 1.0
        Ki = 0.0
        Kd = 0.1

        self.integral += error
        derivative = error - self.prev_error
        self.prev_error = error

        return -(Kp * error + Ki * self.integral + Kd * derivative)


    def _determine_angle_relative_to_walls(self, ranges):
        n = len(ranges)
        deg_per_beam = 360.0 / n

        left_beam = ranges[CENTER_BEAM + 10]
        back_left_beam = ranges[CENTER_BEAM + 22]
        right_beam = ranges[CENTER_BEAM - 10]
        back_right_beam = ranges[CENTER_BEAM - 22]

        # beam angles relative to forward (positive = left)
        left_angle = math.radians(10 * deg_per_beam)
        back_left_angle = math.radians(22 * deg_per_beam)
        right_angle = math.radians(-10 * deg_per_beam)
        back_right_angle = math.radians(-22 * deg_per_beam)

        # project beam endpoints onto the left wall
        lx1 = left_beam * math.cos(left_angle)
        ly1 = left_beam * math.sin(left_angle)
        lx2 = back_left_beam * math.cos(back_left_angle)
        ly2 = back_left_beam * math.sin(back_left_angle)

        # wall direction (rear hit → front hit)
        left_wall_angle = math.atan2(ly1 - ly2, lx1 - lx2)

        # project beam endpoints onto the right wall
        rx1 = right_beam * math.cos(right_angle)
        ry1 = right_beam * math.sin(right_angle)
        rx2 = back_right_beam * math.cos(back_right_angle)
        ry2 = back_right_beam * math.sin(back_right_angle)

        right_wall_angle = math.atan2(ry1 - ry2, rx1 - rx2)

        # normalize to [-pi/2, pi/2] (parallel to walls ≈ 0)
        if left_wall_angle > math.pi / 2:
            left_wall_angle -= math.pi
        elif left_wall_angle < -math.pi / 2:
            left_wall_angle += math.pi

        if right_wall_angle > math.pi / 2:
            right_wall_angle -= math.pi
        elif right_wall_angle < -math.pi / 2:
            right_wall_angle += math.pi

        return (left_wall_angle + right_wall_angle) / 2

    def _maintain_distance_from_wall(self, ranges, target_distance, beam):
        distance = ranges[beam]
        error = target_distance - distance
        if error > 0:
            return 0.05
        else:
            return -0.05


