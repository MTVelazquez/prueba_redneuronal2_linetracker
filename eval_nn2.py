# eval_nn2.py
# Evaluación de un genoma/red con lógica de 8 sensores discretos:
# posiciones {-4,-3,-2,-1, 1,2,3,4}, banda central |idx|<=1,
# compensación simétrica (lo que resto a L lo sumo a R),
# base adaptativa, derivada filtrada y límites de aceleración.
# Incluye STOP box, pérdida de línea, guardia de giro/estancamiento
# y corte por fitness negativo.

import time, math, yaml, argparse
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# ----------------- Defaults seguros -----------------
WHEEL_D       = 0.050
MAX_SPEED     = 1.20
THRESH        = 0.30
STOP_FRAMES   = 10
MAX_EPISODE_T = 30.0     # s, seguridad

# Control base (PD + base adaptativa)
KP        = 0.55
KD        = 0.10
D_ALPHA   = 0.30
BASE_MIN  = 0.28
BASE_MAX  = 0.95
ADAPT_K   = 0.85
ACC_LIM   = 6.0          # norm/seg
CENTER_B  = 1.0          # banda -1..1 (índice discreto)

# Guards
LOST_LINE_MAX   = 20     # frames seguidos sin ver negro -> terminar
STILL_MAX       = 30     # frames casi sin desplazamiento -> terminar

# Recompensa
R_W_TRACK   = 2.0        # seguir línea
R_W_SPEED   = 0.5        # premiar avance (base alta cuando centrado)
R_W_SMOOTH  = 0.04       # penalizar cambios bruscos
R_P_LOST    = 3.0        # penalizar pérdida de línea
R_FINISH_B  = 800.0      # bonus por terminar
R_FINISH_TW = 6.0        # castigo por tiempo (se resta B*min(1,t/TW))

def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x

def load_cfg(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}

def connect(port):
    client = RemoteAPIClient('localhost', int(port))
    sim = client.getObject('sim')
    return client, sim

def get_handles(sim):
    left  = sim.getObject('/LineTracer/DynamicLeftJoint')
    right = sim.getObject('/LineTracer/DynamicRightJoint')
    cams  = [sim.getObject(f'/LineTracer/lineSensor[{i}]') for i in range(8)]
    body  = sim.getObject('/LineTracer')
    return left, right, cams, body

def vision_mask(sim, cams, threshold):
    """Devuelve (mask[8] con 0/1, black_count)."""
    mask = np.zeros(8, dtype=np.uint8)
    for i,h in enumerate(cams):
        img, res = sim.getVisionSensorImg(h)   # res = [w,h]
        w, hh = int(res[0]), int(res[1])
        buf = np.frombuffer(img, dtype=np.uint8)
        gray = buf.reshape(hh, w, 3).mean() / 255.0
        mask[i] = 1 if gray < threshold else 0
    return mask, int(mask.sum())

def set_wheels(sim, left, right, nL, nR):
    nL = clamp(float(nL), -1.0, 1.0)
    nR = clamp(float(nR), -1.0, 1.0)
    vL = nL * MAX_SPEED
    vR = nR * MAX_SPEED
    wL = vL / (WHEEL_D*0.5)
    wR = vR / (WHEEL_D*0.5)
    sim.setJointTargetVelocity(left,  wL)
    sim.setJointTargetVelocity(right, wR)

def default_controller(mask, prev_idx, d_filt, dt):
    """
    Control "core" con los 8 sensores:
    - posiciones {-4,-3,-2,-1, 1,2,3,4}
    - centroide discreto -> err_idx in [-4,4] (sin 0)
    - normalización a [-1,1] para KP/KD
    - compensación simétrica: L=base-corr, R=base+corr
    """
    positions = np.array([-4,-3,-2,-1, 1,2,3,4], dtype=np.float32)
    black = int(mask.sum())

    # Pérdida total de línea
    if black == 0:
        return None  # el caller hará "búsqueda"

    err_idx = float(np.dot(mask, positions)) / float(black)   # [-4,4]\{0}
    err = err_idx / 4.0                                      # [-1,1]
    d_raw = (err_idx - prev_idx) / max(1e-6, dt)
    d_filt = D_ALPHA * d_filt + (1.0 - D_ALPHA) * d_raw

    # banda central: |idx| <= 1 -> silenciosa
    if abs(err_idx) <= CENTER_B:
        err_eff = 0.0
    else:
        err_eff = err

    corr = KP * err_eff + KD * (d_filt / 4.0)

    # base adaptativa
    base = BASE_MAX - (BASE_MAX-BASE_MIN) * min(1.0, ADAPT_K * abs(err_idx) / 4.0)

    # boost leve en recta
    if abs(err_idx) <= 0.75 and abs(corr) < 0.08:
        base = clamp(base + 0.10, BASE_MIN, 1.0)

    targetL = clamp(base - corr, 0.05, 1.00)
    targetR = clamp(base + corr, 0.05, 1.00)
    return targetL, targetR, err_idx, d_filt, base, corr

def evaluate_genome(
    genome,
    port,
    cfg,
    kill_on_negative=True,
    spin_guard=True,
    verbose=False
):
    """
    Evalúa un 'genome' (puede ser None o un objeto con .forward(obs)->np.array)
    en el puerto 'port'. Devuelve (fitness, info_dict).
    """
    # Pesos de reward desde config (si existen)
    rw = cfg.get("reward", {})
    w_track  = float(rw.get("w_track",  R_W_TRACK))
    w_speed  = float(rw.get("w_speed",  R_W_SPEED))
    w_smooth = float(rw.get("w_smooth", R_W_SMOOTH))
    p_lost   = float(rw.get("p_lost",   R_P_LOST))
    bonus    = float(rw.get("finish_bonus", R_FINISH_B))
    t_w      = float(rw.get("finish_time_window", R_FINISH_TW))

    # Umbrales, control, guards desde config (fallback a defaults)
    threshold     = float(cfg.get("threshold", THRESH))
    stop_frames   = int(cfg.get("stop_frames", STOP_FRAMES))
    max_t         = float(cfg.get("max_time", MAX_EPISODE_T))
    lost_line_max = int(cfg.get("lost_line_max", LOST_LINE_MAX))
    still_max     = int(cfg.get("still_max", STILL_MAX))

    # Conexión
    client, sim = connect(port)
    left, right, cams, body = get_handles(sim)

    # Sim stepping
    sim.setStepping(True)
    # startSimulation puede fallar si ya está corriendo: capturamos
    try: sim.startSimulation()
    except: pass

    # Paso de simulación
    try:
        dt = sim.getSimulationTimeStep()
        if not (isinstance(dt,(float,int)) and dt>0): dt = 0.05
    except: dt = 0.05

    # Estados de control
    prev_idx = 0.0
    d_filt   = 0.0
    prev_L   = 0.0
    prev_R   = 0.0
    stop_ctr = 0
    lost_ctr = 0
    still_ctr= 0
    last_pos = None
    last_corr_sign = 0.0

    fitness = 0.0
    t0 = sim.getSimulationTime()

    # Bucle
    try:
        while True:
            t = sim.getSimulationTime()
            if (t - t0) > max_t:
                if verbose: print("[TIMEOUT] episodio agotó tiempo")
                break

            # Lectura sensores
            mask, black = vision_mask(sim, cams, threshold)

            # STOP box
            if black == 8:
                stop_ctr += 1
                if stop_ctr >= stop_frames:
                    # bonus decreciente con el tiempo
                    time_pen = bonus * min(1.0, (t - t0)/max(1e-6, t_w))
                    fitness += (bonus - time_pen)
                    if verbose: print(f"[STOP] t={t-t0:.2f}s fitness+={bonus-time_pen:.1f}")
                    set_wheels(sim, left, right, 0.0, 0.0)
                    break
            else:
                stop_ctr = 0

            # Control “core”
            out = default_controller(mask, prev_idx, d_filt, dt)

            if out is None:
                # Pérdida total de línea -> giro de búsqueda
                lost_ctr += 1
                spin = 1.0 if last_corr_sign>=0 else -1.0
                targetL = max(BASE_MIN, 0.10) * (-spin)
                targetR = max(BASE_MIN, 0.10) * ( spin)
                err_idx = 4.0 * spin   # “muy descentrado”
                base = BASE_MIN
                corr = spin * 0.4
            else:
                lost_ctr = 0
                targetL, targetR, err_idx, d_filt, base, corr = out
                last_corr_sign = np.sign(corr)
                prev_idx = err_idx

            # Slew-rate
            max_step = ACC_LIM * dt
            nextL = prev_L + np.clip(targetL - prev_L, -max_step, max_step)
            nextR = prev_R + np.clip(targetR - prev_R, -max_step, max_step)

            # Movimiento
            set_wheels(sim, left, right, nextL, nextR)

            # -------- Recompensa paso a paso --------
            err_norm = abs(err_idx) / 4.0  # [0..1], 0 centro, 1 peor
            r_track  = (1.0 - err_norm)    # más cerca del centro => mayor
            r_speed  = base                # más base cuando estamos rectos
            r_smooth = -((nextL-prev_L)**2 + (nextR-prev_R)**2)

            step_r = w_track*r_track + w_speed*r_speed + w_smooth*r_smooth
            if black == 0:
                step_r -= p_lost  # penalización cuando no hay línea

            fitness += step_r

            # -------- Guards / cortes tempranos --------
            # 1) Demasiados frames sin línea
            if lost_ctr >= lost_line_max:
                if verbose: print(f"[GUARD] pérdida de línea ({lost_ctr} frames)")
                break

            # 2) Estancado / girando en sitio (poco desplazamiento)
            try:
                pos = sim.getObjectPosition(body, -1)
                if last_pos is not None:
                    d = math.dist(pos, last_pos)
                    if d < 1e-3: still_ctr += 1
                    else:        still_ctr = 0
                last_pos = pos
            except: pass

            if spin_guard and still_ctr >= still_max:
                if verbose: print(f"[GUARD] estancado ({still_ctr} frames)")
                break

            # 3) Fitness negativo sostenido
            if kill_on_negative and fitness < -50.0:  # umbral seguro
                if verbose: print(f"[GUARD] fitness negativo ({fitness:.1f})")
                break

            prev_L, prev_R = nextL, nextR
            sim.step()

    finally:
        # parar siempre
        try: sim.stopSimulation()
        except: pass

    info = {
        "time": float(sim.getSimulationTime() - t0),
        "fitness": float(fitness)
    }
    return float(fitness), info


# ------------- CLI opcional (para pruebas manuales) -------------
def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23000)
    ap.add_argument("--cfg", type=str, default="config/config.yaml")
    ap.add_argument("--kill_on_negative", type=int, default=1)
    ap.add_argument("--spin_guard", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.cfg)
    fit, info = evaluate_genome(
        genome=None,
        port=args.port,
        cfg=cfg,
        kill_on_negative=bool(args.kill_on_negative),
        spin_guard=bool(args.spin_guard),
        verbose=args.verbose
    )
    print(f"[EVAL] fitness={fit:.2f}  info={info}")

if __name__ == "__main__":
    _cli()
