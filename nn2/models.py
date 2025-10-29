
import numpy as np

def xavier_init(fan_in, fan_out):
    limit = np.sqrt(6.0 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, (fan_out, fan_in)).astype(np.float32)

def build_genome(n_in, hidden, n_out, g_out_init=1.35):
    return {
        "W1": xavier_init(n_in, hidden),
        "b1": np.zeros((hidden,), np.float32),
        "W2": xavier_init(hidden, n_out),
        "b2": np.zeros((n_out,), np.float32),
        "g_out": np.array([g_out_init], dtype=np.float32),
    }

def nn_forward(g, x, gmin=0.8, gmax=2.0):
    x = np.asarray(x, dtype=np.float32)
    h = np.tanh(g["W1"] @ x + g["b1"])
    y = np.tanh(g["W2"] @ h + g["b2"])
    gout = float(np.clip(g["g_out"][0], gmin, gmax))
    return (y * gout).astype(np.float32)

def crossover(a, b, rate=0.5):
    child = {}
    for k in a.keys():
        if a[k].shape == ():
            child[k] = (a[k] if np.random.rand()<rate else b[k]).copy()
        else:
            mask = np.random.rand(*a[k].shape) < rate
            child_arr = np.where(mask, a[k], b[k])
            child[k] = child_arr.copy()
    return child

def mutate(g, sigma=0.1, rate=0.1, gmin=0.8, gmax=2.0):
    out = {}
    for k, v in g.items():
        m = v.copy()
        if k == "g_out":
            m += np.random.normal(0.0, sigma*0.5, m.shape).astype(np.float32)
            m = np.clip(m, gmin, gmax)
        else:
            mask = (np.random.rand(*m.shape) < rate)
            m[mask] += np.random.normal(0.0, sigma, mask.sum()).astype(np.float32)
            m = np.clip(m, -10.0, 10.0)
        out[k] = m
    return out
