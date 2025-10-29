
import json, yaml, numpy as np
from .env_coppelia import CoppeliaEnv
from .models import nn_forward

def load_cfg(path):
    with open(path,"r",encoding="utf-8") as f:
        return yaml.safe_load(f)

def run_eval(cfg_path="config.yaml", genome_path="best_genome_final.json", max_steps=4000):
    cfg = load_cfg(cfg_path)
    env = CoppeliaEnv(cfg)
    with open(genome_path,"r",encoding="utf-8") as f:
        g = json.load(f)
    env.start()
    steps=0
    try:
        while not env.is_stopped() and steps<max_steps:
            bits, grays = env.read()
            black = bits.sum()
            pos_raw, pos, conf, dpos = env.line_centroid(bits, grays)
            edge_d = env.edge_density(bits)
            curve  = env.curve_factor(pos, dpos, bits)
            search = 0.0 if black>0 else 1.0
            x = np.concatenate([bits.astype(np.float32), np.array([pos,dpos,search,edge_d,curve],np.float32)],0)
            y = nn_forward(g, x, cfg["nn"]["output_gain_min"], cfg["nn"]["output_gain_max"])
            L = float(np.clip(y[0], -1.0, 1.0))
            R = float(np.clip(y[1], -1.0, 1.0))
            L = max(cfg["robot"]["min_cmd"], min(cfg["robot"]["max_cmd"], L))
            R = max(cfg["robot"]["min_cmd"], min(cfg["robot"]["max_cmd"], R))
            L,R = env.limit_output(L,R)
            env.set_norm(L,R)
            if env.detect_stop(black):
                print("[EVAL] STOP reached.")
                break
            steps+=1
            env.step()
    finally:
        env.set_norm(0.0,0.0); env.stop()
    print(f"[EVAL DONE] steps={steps}")
