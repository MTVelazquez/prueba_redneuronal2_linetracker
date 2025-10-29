
import numpy as np

class RewardShaper:
    def __init__(self, cfg):
        self.cfg = cfg
        self.w = cfg["fitness"]
        self.reset()

    def reset(self):
        self.prev_cmd = np.zeros(2, np.float32)
        self.osc_hist = []
        self.steps = 0
        self.in_search = False
        self.gap_frames = 0
        self.completed = False
        self.stop_enter_time = None
        self.start_time = None
        self.progress_score = 0.0

    def start(self, t0):
        self.start_time = t0

    def step_reward(self, dt, bits, pos, dpos, conf, base, corr, cmd, events):
        w = self.w
        r = 0.0
        black = bits.sum()
        on_line = (black > 0) and (conf >= self.cfg["features"]["line_confidence_min"])
        if not on_line:
            r += w["off_line"]
        if events.get("gap", False):
            self.gap_frames += 1
            r += w["gap_time_penalty"]
            self.in_search = True
        else:
            self.gap_frames = 0
        if on_line and self.in_search:
            r += 30.0
            self.in_search = False

        center_bonus = max(0.0, 1.0 - min(1.0, abs(pos)/3.5)) * w["center_bonus"]
        speed_term   = (cmd[0]+cmd[1])*0.5 * w["speed"]
        r += center_bonus + speed_term

        du = np.linalg.norm(cmd - self.prev_cmd)
        r += w["smoothness"] * du

        sign = 1 if corr>0 else (-1 if corr<0 else 0)
        if self.osc_hist and sign != 0 and self.osc_hist[-1] != 0 and sign != self.osc_hist[-1]:
            r += w["oscillation"]
        self.osc_hist.append(sign)
        if len(self.osc_hist) > 100: self.osc_hist.pop(0)

        if events.get("fake_parallel", False) and abs(pos) > 1.5:
            r += w["fake_parallel_penalty"]
        if events.get("fork_cross", False) and abs(pos) > 2.0:
            r += w["fork_wrong"]

        if on_line and abs(pos) < 2.0:
            self.progress_score += 1.0
            r += w["progress"]

        r += w["time_penalty_per_step"]

        self.prev_cmd = cmd.copy()
        self.steps += 1
        return r

    def stop_reward(self, t):
        w = self.w
        if self.completed or self.start_time is None:
            return 0.0
        self.completed = True
        elapsed = max(1e-3, t - self.start_time)
        return w["complete_bonus"] + w["time_scale_bonus"] * (60.0 / elapsed)
