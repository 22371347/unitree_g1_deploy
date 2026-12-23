import numpy as np


class Heading:
    def __init__(self, kp=0.020, ki=0.001, bias=-0.12):
        self.kp, self.ki, self.bias = kp, ki, bias
        self.integral = 0.0

    def trim(self, yaw, target):
        error = (np.clip(target, -15.0, 15.0) - 6.0 - yaw + 180.0) % 360.0 - 180.0
        self.integral = float(
            np.clip(self.integral + self.ki * error * 0.02, -0.25, 0.25)
        )
        return float(np.clip(self.bias + self.integral + self.kp * error, -0.25, 0.25))
