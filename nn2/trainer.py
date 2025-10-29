
from __future__ import annotations
import os, json, math, time, random
import numpy as np
import yaml
from dataclasses import dataclass
from .env_coppelia import CoppeliaEnv, clamp
from .models import build_genome, nn_forward, crossover, mutate
from .reward import RewardShaper

def load_cfg(path):
    with open(path,"r",encoding="utf-8") as f:
        return yaml.safe_load(f)

def select_tournament(fitnesses, k=3):
    idxs = np.random.choice(len(fitnesses), size=k, replace=False)
    best = max(idxs, key=lambda i: fitnesses[i])
    return best

def anneal_sigma(s0, s1, gen, gens):
    a = gen/ max(1,gens-1)
    return (1-a)*s0 + a*s1

def run_episode(env:CoppeliaEnv, cfg, genome, max_steps=4000, print_every=12, csv=None):
    env.start()
    dt = env.dt()
    rew = RewardShaper(cfg)
    rew.reset()
    t0 = env.t()
    rew.start(t0)
    steps=0; total_r=0.0
    was_on_line = True
    stop_clean = False
    try:
        while not env.is_stopped() and steps<max_steps:
            bits, grays = env.read()
            black_cnt = int(bits.sum())
            pos_raw, pos, conf, dpos = env.line_centroid(bits, grays)

            gap = env.detect_gap(black_cnt, was_on_line)
            fake_par = env.detect_fake_parallel(bits)
            fork_cross = env.detect_fork_or_cross(bits)
            events = {"gap":gap,"fake_parallel":fake_par,"fork_cross":fork_cross,"was_on_line":was_on_line}

            edge_d = env.edge_density(bits)
            curve = env.curve_factor(pos, dpos, bits)
            search_flag = 0.0 if black_cnt>0 else 1.0
            x = np.concatenate([bits.astype(np.float32),
                                np.array([pos, dpos, search_flag, edge_d, curve],dtype=np.float32)], axis=0)

            y = nn_forward(genome, x,
                           cfg["nn"]["output_gain_min"], cfg["nn"]["output_gain_max"])
            target_L = float(np.clip(y[0], -1.0, 1.0))
            target_R = float(np.clip(y[1], -1.0, 1.0))

            target_L = max(cfg["robot"]["min_cmd"], min(cfg["robot"]["max_cmd"], target_L))
            target_R = max(cfg["robot"]["min_cmd"], min(cfg["robot"]["max_cmd"], target_R))

            cmdL, cmdR = env.limit_output(target_L, target_R)
            env.set_norm(cmdL, cmdR)

            r = rew.step_reward(env.dt(), bits, pos, dpos, conf, 0.0, 0.0, np.array([cmdL,cmdR],np.float32), events)
            total_r += r

            if env.detect_stop(black_cnt):
                stop_clean = True
                total_r += rew.stop_reward(env.t())
                break

            was_on_line = (black_cnt>0 and conf>=cfg["features"]["line_confidence_min"])
            steps+=1
            if (steps % print_every)==0:
                print(f"[t={env.t():.2f}s] pos={pos:+.3f} conf={conf:.2f} d={dpos:+.3f} cmd=({cmdL:.2f},{cmdR:.2f}) black={black_cnt} r={r:.1f}")
            env.step()
    finally:
        env.set_norm(0.0,0.0)
        env.stop()
    return total_r, steps, stop_clean

def train(cfg_path="config.yaml", resume_best_path=None, out_dir=".", seed=42):
    random.seed(seed); np.random.seed(seed)
    cfg = load_cfg(cfg_path)
    env = CoppeliaEnv(cfg)
    nnc = cfg["nn"]
    ga  = cfg["ga"]
    pop_size = int(ga["pop_size"])

    pop = []
    if resume_best_path and os.path.exists(resume_best_path):
        with open(resume_best_path,"r",encoding="utf-8") as f:
            best = json.load(f)
        pop.append(best)
    while len(pop)<pop_size:
        pop.append(build_genome(nnc["input_dim"], nnc["hidden"], nnc["output_dim"], nnc["output_gain_init"]))

    best_fit=-1e9; best_gen=None

    for gen in range(int(ga["generations"])):
        fitnesses=[]; steps_arr=[]; completes=0
        print(f"\n=== Generation {gen+1}/{ga['generations']} ===")
        for i,g in enumerate(pop):
            fit, steps, done = run_episode(env, cfg, g, print_every=cfg["logging"]["print_every_steps"])
            fitnesses.append(fit); steps_arr.append(steps); completes += int(done)
            if fit>best_fit: best_fit=fit; best_gen=g
            print(f"  [{i+1}/{pop_size}] fit={fit:.1f} steps={steps} done={done}")
        print(f"Gen summary: mean_fit={np.mean(fitnesses):.1f} best_fit={np.max(fitnesses):.1f} completes={completes}/{pop_size}")

        elite_n = max(1, int(pop_size*ga["elite_frac"]))
        elite_idx = np.argsort(fitnesses)[-elite_n:][::-1]
        elites = [pop[i] for i in elite_idx]

        new_pop = elites.copy()
        sigma = anneal_sigma(ga["mut_sigma_start"], ga["mut_sigma_end"], gen, ga["generations"])
        while len(new_pop)<pop_size:
            if np.random.rand() < ga["crossover_rate"] and len(elites)>=2:
                a = elites[np.random.randint(0,len(elites))]
                b = elites[np.random.randint(0,len(elites))]
                child = crossover(a,b, rate=0.5)
            else:
                parent = elites[np.random.randint(0,len(elites))]
                child = {k:v.copy() for k,v in parent.items()}
            child = mutate(child, sigma=sigma, rate=ga["mutation_rate"],
                           gmin=cfg["nn"]["output_gain_min"], gmax=cfg["nn"]["output_gain_max"])
            new_pop.append(child)
        pop = new_pop[:pop_size]

        if (gen+1) % int(ga["checkpoints_every"])==0:
            path = os.path.join(out_dir, f"checkpoint_gen_{gen+1}.json")
            with open(path,"w",encoding="utf-8") as f:
                json.dump(best_gen, f)

    best_path = os.path.join(out_dir,"best_genome_final.json")
    with open(best_path,"w",encoding="utf-8") as f:
        json.dump(best_gen, f)
    print(f"[TRAIN END] best saved -> {best_path}")
