class PID(object):
    def __init__(self, kp=1.0, ki=0.0, kd=0.0, setpoint=0.0):
        # PID parameters
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint

        # Time tracking for integral and derivative terms
        self.time_extract = time.monotonic
        self._last_time = self.time_extract()

        # PID internal states
        self._last_state = None
        self._integral = 0

    def __call__(self, state):

        # Calculate error
        error = self.setpoint - state
        
        # Calculate derivative of the error
        d_state = state - self._last_state if self._last_state is not None else 0
        d_error = -d_state

        # Time elapsed since last call
        now = self.time_extract()
        d_time = now - self._last_time
        d_time = d_time if d_time != 0 else 1e-12  # Avoid division by zero

        # Proportional term
        P = self.kp * error

        # Integral term
        self._integral += error * d_time
        I = self.ki * self._integral

        # Derivative term
        D = self.kd * (d_error / d_time)

        # PID output (Control signal)
        output = P + I + D

        # Store current state and time for next iteration
        self._last_state = state
        self._last_time = now

        return output

pid_controller = PID(kp=0.05, ki=0, kd=0.05 setpoint=0.0)

steering_angle = pid_controller(error)



## ĐÔgn 
def Limit(value, MaxValue, MinValue):#Hàm giới hạm giá trị trong một khoảng
    if (value >= MaxValue):
        value = MaxValue
    elif (value <= MinValue):
        value = MinValue
    return value
class PID:
    def __init__(self, Kp, Ki, Kd, Setpoint):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.Setpoint = Setpoint
        self.error=0
        self.errorLast=0
        self.Proportion=0
        self.IntegrationStored=0
        self.Derivation=0
        self.output=0
    lastTime = time.time()
    def calculate(self, actual_value, SampleTime,IntegrationSaturated, MaxValue, MinValue):
        currentTime = time.time()
        if (currentTime-self.lastTime>=SampleTime):
            self.error = self.Setpoint - actual_value
            #P term
            self.Proportion = self.Kp * self.error
            #I term
            self.IntegrationStored +=self.Ki * (self.error+self.errorLast)/2*SampleTime
            self.IntegrationStored = Limit(self.IntegrationStored,IntegrationSaturated,-IntegrationSaturated)#Tránh windup
            #D term
            self.Derivation =self.Kd * (self.error - self.errorLast)/SampleTime
            #Output
            self.output = self.Proportion + self.IntegrationStored + self.Derivation
            self.output = Limit(self.output,MaxValue,MinValue)#Giới hạn output
            self.lastTime = currentTime
        return self.output
pid =PID(Kp=0.2,Ki=0.01,Kd=0, Setpoint=100)

steering_angle = pid.calculate(error, SampleTime=0.1,IntegrationSaturated=100, MaxValue=100, MinValue=-100)
