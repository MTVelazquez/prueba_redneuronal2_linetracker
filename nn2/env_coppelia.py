
from __future__ import annotations
import numpy as np, math, typing as T, time
from dataclasses import dataclass, field
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

def clamp(x, lo, hi):
    return lo if x<lo else hi if x>hi else x

def ema(prev, new, alpha):
    a = clamp(alpha,0.0,1.0)
    return a*prev + (1.0-a)*new

def majority_1d(bits:np.ndarray, k:int=3)->np.ndarray:
    if k<=1: return bits.copy()
    if k%2==0: k+=1
    n=bits.size; out=bits.copy(); h=k//2
    for i in range(n):
        lo=max(0,i-h); hi=min(n,i+h+1)
        win=bits[lo:hi]; ones=int(win.sum()); zeros=win.size-ones
        out[i]=1 if ones>=zeros else 0
    return out

@dataclass
class SensorCalib:
    thr: float
    hi: float
    lo: float
    ema_gray: float
    bin_state: int

class CoppeliaEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.client = RemoteAPIClient(cfg["sim"]["host"], int(cfg["sim"]["port"]))
        self.sim = self.client.getObject('sim')
        self.sim.setStepping(bool(cfg["sim"]["stepping"]))
        s = cfg["sensors"]
        self.left = self.sim.getObject(s["left_motor"])
        self.right= self.sim.getObject(s["right_motor"])
        self.cams  = [self.sim.getObject(s["path_format"].format(i)) for i in range(int(s["count"]))]
        try: self.SIM_STOPPED = int(self.sim.simulation_stopped)
        except: self.SIM_STOPPED = 0
        self.n = int(s["count"])
        self.gray_last = np.full((self.n,), s["threshold_base"], np.float32)
        self.calib = [SensorCalib(
            thr=s["threshold_base"],
            hi=s["threshold_base"]+s["hysteresis"]*0.5,
            lo=s["threshold_base"]-s["hysteresis"]*0.5,
            ema_gray=s["threshold_base"],
            bin_state=0
        ) for _ in range(self.n)]
        self.positions = np.linspace(cfg["features"]["pos_left"], cfg["features"]["pos_right"], self.n).astype(np.float32)
        self.deriv_ema_alpha = cfg["features"]["deriv_ema_alpha"]
        self.prev_pos = 0.0
        self.deriv_f = 0.0
        self.last_cmd = (0.0,0.0)
        self.last_corr = 0.0
        self.lim_prev = (0.0,0.0)
        self.last_slew = (0.0,0.0)
        self.search_mag = cfg["search"]["min"]
        self.search_dir = 1.0
        self.frames_in_stop = 0
        self.frames_in_gap = 0

    def start(self): self.sim.startSimulation()
    def stop(self): self.sim.stopSimulation()
    def step(self): self.sim.step()
    def t(self)->float: return float(self.sim.getSimulationTime())
    def dt(self)->float:
        try:
            v=self.sim.getSimulationTimeStep()
            return float(v) if isinstance(v,(int,float)) and v>0 else 0.05
        except: return 0.05
    def is_stopped(self)->bool: return int(self.sim.getSimulationState()) == self.SIM_STOPPED

    def set_norm(self, L:float,R:float):
        m = self.cfg["robot"]
        vL = clamp(L, -1.0, 1.0) * m["max_speed_mps"]
        vR = clamp(R, -1.0, 1.0) * m["max_speed_mps"]
        wL = vL * 2.0 / m["wheel_diameter_m"]
        wR = vR * 2.0 / m["wheel_diameter_m"]
        self.sim.setJointTargetVelocity(self.left,  wL)
        self.sim.setJointTargetVelocity(self.right, wR)

    def read_sensor_image(self, h):
        img, res = self.sim.getVisionSensorImg(h)
        w, hres = int(res[0]), int(res[1])
        buf = np.frombuffer(img, dtype=np.uint8)
        frame = buf.reshape(hres, w, 3).astype(np.float32) / 255.0
        gray = frame.mean(axis=2)
        return gray

    def read(self):
        s = self.cfg["sensors"]
        bits = np.zeros((self.n,), np.uint8)
        grays = np.zeros((self.n,), np.float32)
        for i,h in enumerate(self.cams):
            gray = self.read_sensor_image(h)
            g = float(np.clip(gray.mean(), s["gray_clip_min"], s["gray_clip_max"]))
            st = self.calib[i]
            st.ema_gray = float(ema(st.ema_gray, g, s["ema_gray_alpha"]))
            st.thr = 0.5*(st.ema_gray + s["threshold_base"])
            st.hi = st.thr + s["hysteresis"]*0.5
            st.lo = st.thr - s["hysteresis"]*0.5
            if st.bin_state==1:
                st.bin_state = 1 if g < st.hi else 0
            else:
                st.bin_state = 1 if g < st.lo else 0
            bits[i] = st.bin_state
            grays[i]= g
            self.gray_last[i]=g
        if s["spatial_majority_k"]>=3:
            bits = majority_1d(bits, k=int(s["spatial_majority_k"])).astype(np.uint8)
        return bits, grays

    def line_centroid(self, bits, grays):
        f = self.cfg["features"]
        w = 1.0 - np.clip(grays, self.cfg["sensors"]["gray_clip_min"], self.cfg["sensors"]["gray_clip_max"])
        sw = float(w.sum())
        if sw <= 1e-6:
            conf=0.0; pos_raw=self.prev_pos
        else:
            pos_raw = float(np.dot(w, self.positions) / sw)
            mean_pos = pos_raw
            var = float(np.dot(w, (self.positions - mean_pos)**2)/(sw+1e-12))
            max_span = (self.positions.max()-self.positions.min())
            var_norm = var/(max_span**2+1e-12)
            conf = float(max(0.0, min(1.0, 1.0 - 2.5*var_norm)))
        pos_eff = 0.0 if abs(pos_raw) < f["deadband"] else pos_raw
        pos_filt = ema(self.prev_pos, pos_eff, f["pos_ema_alpha"])
        d_raw = (pos_filt - self.prev_pos) / max(self.dt(), 1e-6)
        self.deriv_f = ema(self.deriv_f, d_raw, self.deriv_ema_alpha)
        self.prev_pos = pos_filt
        return pos_raw, pos_filt, conf, self.deriv_f

    def detect_stop(self, black_cnt):
        if black_cnt >= self.n:
            self.frames_in_stop += 1
        else:
            self.frames_in_stop = 0
        return self.frames_in_stop >= self.cfg["stop_logic"]["stop_confirm_frames"]

    def detect_gap(self, black_cnt, was_on_line):
        if black_cnt == 0 and was_on_line:
            self.frames_in_gap += 1
        else:
            self.frames_in_gap = 0
        return self.frames_in_gap > 2

    def detect_fake_parallel(self, bits):
        left = int(bits[0] + bits[1]) >= 2
        right= int(bits[-2] + bits[-1]) >= 2
        center= int(bits[3] + bits[4]) >= 1
        return (left or right) and not center

    def detect_fork_or_cross(self, bits):
        left = int(bits[0] + bits[1]) >= 1
        right= int(bits[-2] + bits[-1]) >= 1
        center= int(bits[3] + bits[4]) >= 1
        return (left and right and center)

    def edge_density(self, bits):
        return (bits[0] + bits[1] + bits[-2] + bits[-1]) / 4.0

    def curve_factor(self, err, d_f, bits):
        pos_span = (self.positions[-1]-self.positions[0])*0.5
        err_rel = max(0.0, min(1.0, abs(err)/max(1e-6,pos_span)))
        rate_rel= max(0.0, min(1.0, abs(d_f)/(pos_span/max(self.dt(),1e-6))))
        return 0.55*err_rel + 0.30*self.edge_density(bits) + 0.25*rate_rel

    def limit_output(self, target_L, target_R):
        m = self.cfg["robot"]
        dt = self.dt()
        accel_cap = m["accel_limit_per_s"] * dt
        jerk_cap  = m["jerk_limit_per_s2"] * dt

        pL,pR = self.lim_prev
        sL,sR = self.last_slew

        desired_slew_L = (target_L - pL)/max(dt,1e-6)
        delta_slew_L   = clamp(desired_slew_L - sL, -jerk_cap, jerk_cap)
        new_slew_L     = clamp(sL + delta_slew_L, -m["accel_limit_per_s"], m["accel_limit_per_s"])
        next_L         = pL + clamp(new_slew_L*dt, -accel_cap, accel_cap)

        desired_slew_R = (target_R - pR)/max(dt,1e-6)
        delta_slew_R   = clamp(desired_slew_R - sR, -jerk_cap, jerk_cap)
        new_slew_R     = clamp(sR + delta_slew_R, -m["accel_limit_per_s"], m["accel_limit_per_s"])
        next_R         = pR + clamp(new_slew_R*dt, -accel_cap, accel_cap)

        next_L = max(m["min_cmd"], min(m["max_cmd"], next_L))
        next_R = max(m["min_cmd"], min(m["max_cmd"], next_R))

        self.last_slew = (new_slew_L, new_slew_R)
        self.lim_prev  = (next_L, next_R)
        return next_L, next_R
