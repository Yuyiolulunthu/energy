# Background NVML sampler. On the cluster we cannot lock the clock, so we log it
# instead: SM clock, temperature, power, and the throttle reason bitmask. These
# become per-window covariates and the basis for dropping throttled runs.
import threading, time
import pynvml as N

# throttle bits that mean "the clock was actively held down during this window"
THROTTLE_MASK = (
    getattr(N, "nvmlClocksThrottleReasonHwSlowdown", 0)
    | getattr(N, "nvmlClocksThrottleReasonSwThermalSlowdown", 0)
    | getattr(N, "nvmlClocksThrottleReasonHwThermalSlowdown", 0)
    | getattr(N, "nvmlClocksThrottleReasonHwPowerBrakeSlowdown", 0)
)


class Telemetry(threading.Thread):
    def __init__(self, gpu=0, hz=10):
        super().__init__(daemon=True)
        self.h = N.nvmlDeviceGetHandleByIndex(gpu)
        self.dt = 1.0 / hz
        self._stop = threading.Event()
        self.samples = []           # (t, sm_mhz, temp_c, power_w, throttled)

    def run(self):
        while not self._stop.is_set():
            try:
                sm = N.nvmlDeviceGetClockInfo(self.h, N.NVML_CLOCK_SM)
                tp = N.nvmlDeviceGetTemperature(self.h, N.NVML_TEMPERATURE_GPU)
                pw = N.nvmlDeviceGetPowerUsage(self.h) / 1000.0
                try: thr = N.nvmlDeviceGetCurrentClocksThrottleReasons(self.h)
                except N.NVMLError: thr = 0
                self.samples.append((time.time(), sm, tp, pw,
                                     int(bool(thr & THROTTLE_MASK))))
            except N.NVMLError:
                pass
            time.sleep(self.dt)

    def stop(self):
        self._stop.set(); self.join()

    def summary(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return dict(sm_mhz=None, temp_c=None, power_w=None,
                        throttled=0, n=0)
        import statistics as st
        return dict(sm_mhz=st.mean(x[1] for x in s),
                    temp_c=max(x[2] for x in s),
                    power_w=st.mean(x[3] for x in s),
                    throttled=int(any(x[4] for x in s)), n=len(s))


def nvml_init(): N.nvmlInit()
def nvml_shutdown(): N.nvmlShutdown()
