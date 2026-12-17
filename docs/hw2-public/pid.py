class PID:
    def __init__(
            self, gain_prop: float, gain_int: float, gain_der: float, sensor_period: float,
            output_limits: tuple[float, float]
            ):
        self.gain_prop = gain_prop
        self.gain_der = gain_der
        self.gain_int = gain_int
        self.sensor_period = sensor_period
        # TODO: define additional attributes you might need
        self.output_limits = output_limits
        # for integral error, I decided to use last 200 rather than all error from the start, because after long flight in one direction an then
        # change of the target to new one (in different direction) I would get very big accumulated error
        self.last_errors = [0]*200
        self.i = 0
        self.sum_errors = 0
        # END OF TODO


    # TODO: implement function which computes the output signal
    # The controller should output only in the range of output_limits
    def output_signal(self, commanded_variable: float, sensor_readings: list[float]) -> float:
        error = commanded_variable - sensor_readings[0]
        error_prev = commanded_variable - sensor_readings[1]
        error_der = (error-error_prev)/self.sensor_period
        
        # for integral I use last 200 observations
        self.sum_errors -= self.last_errors[self.i]
        self.last_errors[self.i] = error*self.sensor_period
        self.sum_errors += self.last_errors[self.i]
        self.i = (self.i+1)%200
        error_int = self.sum_errors
        
        output = self.gain_prop*error + self.gain_der*error_der + self.gain_int*error_int
        
        output = min(output, self.output_limits[1])
        output = max(output, self.output_limits[0])
        
        return output
    # END OF TODO
