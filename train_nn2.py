# train_nn2.py
# GA + NN para red_neuronal_2
# - Evolvea una mini-MLP (5->8->2) que MODULA el controlador base:
#   salida[0] -> factor de corrección (corr_scale in [0.5, 1.5])
#   salida[1] -> factor de base      (base_scale in [0.8, 1.2])
# - Usa evaluate_genome() de eval_nn2.py (que aplica esos factores si el genome!=None)
# - Soporta modo "sólo evaluar" (--just_eval 1 --model best_genome_final.json)

import os, sys, json, time, math, random, argparse, pathlib
import numpy as np
import yaml

from eval_nn2 import evaluate_genome  # usa la lógica de sensores {-4..-1,1..4}

# ---------------------- Utilidades ----------------------

def load_cfg(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}

def ensure_dir(p):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)

# ---------------------- Modelo --------------------------

class Genome:
    """
    MLP mínima:
      obs = [err_idx/4, d_filt/40, black/8, base, last_corr]
      h = tanh(obs @ W1 + b1)   shape: (8,)
      out = tanh(h @ W2 + b2)   shape: (2,)
      s_corr = 1 + 0.5*out[0]   in [0.5, 1.5]
      s_base = 1 + 0.2*out[1]   in [0.8, 1.2]
    """
    def __init__(self, W1=None, b1=None, W2=None, b2=None, uid=None):
        self.W1 = np.random.randn(5, 8)*0.2 if W1 is None else np.array(W1, dtype=np.float32)
        self.b1 = np.zeros(8, dtype=np.float32) if b1 is None else np.array(b1, dtype=np.float32)
        self.W2 = np.random.randn(8, 2)*0.2 if W2 is None else np.array(W2, dtype=np.float32)
        self.b2 = np.zeros(2, dtype=np.float32) if b2 is None else np.array(b2, dtype=np.float32)
        self.uid = uid if uid is not None else random.randint(1, 10_000_000)

    def forward(self, obs):
        # obs: np.array shape(5,)
        h = np.tanh(obs @ self.W1 + self.b1)
        out = np.tanh(h @ self.W2 + self.b2)
        s_corr = 1.0 + 0.5*out[0]  # [0.5, 1.5]
        s_base = 1.0 + 0.2*out[1]  # [0.8, 1.2]
        return np.array([s_corr, s_base], dtype=np.float32)

    # Alias por compatibilidad
    def act(self, obs): return self.forward(obs)

    def to_json(self):
        return {
            "uid": self.uid,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist()
        }

    @staticmethod
    def from_json(obj):
        return Genome(obj["W1"], obj["b1"], obj["W2"], obj["b2"], uid=obj.get("uid"))

    def clone(self):
        return Genome(self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())

# ---------------------- GA ops --------------------------

def mutate(g: Genome, sigma=0.08, p=0.9):
    c = g.clone()
    if random.random() < p: c.W1 += np.random.randn(*c.W1.shape)*sigma
    if random.random() < p: c.b1 += np.random.randn(*c.b1.shape)*sigma
    if random.random() < p: c.W2 += np.random.randn(*c.W2.shape)*sigma
    if random.random() < p: c.b2 += np.random.randn(*c.b2.shape)*sigma
    return c

def crossover(a: Genome, b: Genome, p=0.5):
    c = a.clone()
    m = np.random.rand(*c.W1.shape) < p; c.W1[m] = b.W1[m]
    m = np.random.rand(*c.b1.shape) < p; c.b1[m] = b.b1[m]
    m = np.random.rand(*c.W2.shape) < p; c.W2[m] = b.W2[m]
    m = np.random.rand(*c.b2.shape) < p; c.b2[m] = b.b2[m]
    return c

# ---------------------- Entrenamiento --------------------

def eval_population(pop, ports, cfg, kill_on_negative=True, spin_guard=True, log=False):
    results = []
    for i, g in enumerate(pop):
        port = ports[i % len(ports)]
        fit, info = evaluate_genome(
            genome=g,                # << se usa dentro de eval_nn2.py
            port=port,
            cfg=cfg,
            kill_on_negative=kill_on_negative,
            spin_guard=spin_guard,
            verbose=False
        )
        results.append((fit, info, g))
        if log:
            print(f"[EVAL] idx={i:02d} port={port}  fitness={fit:.3f}  t={info.get('time',0):.2f}s")
    return results

def train(args):
    cfg = load_cfg(args.cfg)
    ensure_dir(args.out)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Población inicial
    pop = [Genome() for _ in range(args.pop)]
    best_fit = -1e9
    best_g = None
    metrics_path = os.path.join(args.out, "training_metrics.csv")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("gen,idx,port,fitness,time,uid\n")

    for gen in range(1, args.gens+1):
        print(f"\n========== GEN {gen}/{args.gens} ==========")
        res = eval_population(
            pop, args.ports, cfg,
            kill_on_negative=bool(args.kill_on_negative),
            spin_guard=bool(args.spin_guard),
            log=True
        )
        # Log y ranking
        res.sort(key=lambda x: x[0], reverse=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            for idx, (fit, info, g) in enumerate(res):
                f.write(f"{gen},{idx},{args.ports[idx%len(args.ports)]},{fit:.6f},{info.get('time',0):.4f},{g.uid}\n")

        top_fit, top_info, top_g = res[0]
        print(f"[GEN {gen}] best_fit={top_fit:.3f}  time={top_info.get('time',0):.2f}s  uid={top_g.uid}")

        if top_fit > best_fit:
            best_fit, best_g = top_fit, top_g.clone()
            with open(os.path.join(args.out, "best_genome_final.json"), "w", encoding="utf-8") as f:
                json.dump(best_g.to_json(), f, indent=2)
            print(f"[SAVE] best_genome_final.json  ({best_fit:.3f})")

        # ---------- Nueva población ----------
        elites = [r[2] for r in res[:args.elite]]
        pool   = [r[2] for r in res[:max(args.elite, args.pop//2)]]

        new_pop = []
        # Mantener élites
        for e in elites:
            new_pop.append(e.clone())
        # Rellenar con cruces + mutaciones
        while len(new_pop) < args.pop:
            a, b = random.sample(pool, 2) if len(pool) >= 2 else (pool[0], pool[0])
            child = crossover(a, b, p=0.5)
            child = mutate(child, sigma=args.mut_sigma, p=0.9)
            new_pop.append(child)
        pop = new_pop

    print(f"\n[END] best_fitness={best_fit:.3f}")
    return best_fit

def just_eval(args):
    cfg = load_cfg(args.cfg)
    # Cargar genome
    with open(args.model, "r", encoding="utf-8") as f:
        g = Genome.from_json(json.load(f))
    port = args.ports[0]
    fit, info = evaluate_genome(
        genome=g, port=port, cfg=cfg,
        kill_on_negative=bool(args.kill_on_negative),
        spin_guard=bool(args.spin_guard),
        verbose=True
    )
    print(f"[EVAL-ONLY] fitness={fit:.3f}  time={info.get('time',0):.2f}s")

# ---------------------- CLI -----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default="config/config.yaml")
    ap.add_argument("--out", type=str, default=".")
    ap.add_argument("--ports", type=int, nargs="+", default=[23000,23001,23002,23003])
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite", type=int, default=4)
    ap.add_argument("--mut_sigma", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--kill_on_negative", type=int, default=1)
    ap.add_argument("--spin_guard", type=int, default=1)

    # modo sólo evaluación
    ap.add_argument("--just_eval", type=int, default=0)
    ap.add_argument("--model", type=str, default="best_genome_final.json")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.out)
    # Guardar un "training" marker para tu conveniencia
    with open(os.path.join(args.out, "training"), "w", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S"))

    if args.just_eval:
        just_eval(args)
    else:
        train(args)
