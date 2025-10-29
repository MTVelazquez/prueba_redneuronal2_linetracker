
# Red Neuronal 2 — Line Follower (GA + NN) con obstáculos

Este paquete replica el pipeline de "line follower ga pack multi" pero adaptado a tus pistas
(dimensiones exactas) y añade detección de obstáculos (START/STOP, gaps 40 mm, falso paralelo 40 mm,
fork/cruce 80/160 mm, U-turn 250 mm, zig-zag 60 mm) y reward shaping para **máxima velocidad**
respetando la línea.

## Requisitos
- Python 3.10+ (probado con 3.13)
- `pip install coppeliasim-zmqremoteapi-client pyyaml numpy`

## Estructura
```
red_neuronal_2/
  config.yaml
  train_nn2.py
  eval_nn2.py
  nn2/
    env_coppelia.py   # I/O con Coppelia + sensores + detectores de obstáculos
    models.py         # Genoma, forward, crossover/mutate con g_out
    reward.py         # Recompensa (tiempo, progreso, centrado, speed, etc.)
    trainer.py        # GA (elitismo, torneo, annealing de sigma, checkpoints)
```

## Correr entrenamiento
1. Abre CoppeliaSim con tu escena (8 sensores en `/LineTracer/lineSensor[i]`).
2. Ejecuta:
```
python train_nn2.py --cfg config.yaml --out .
```
- Guarda `best_genome_final.json` y `checkpoint_gen_*.json`.

## Evaluación
```
python eval_nn2.py --cfg config.yaml --genome best_genome_final.json
```

## Notas de reward
- **Objetivo**: completar de START a **STOP** lo más rápido posible **encima** de la línea.
- **Bonos**: `complete_bonus` + `time_scale_bonus * (60 / tiempo)`.
- **Velocidad**: recompensa por duty medio alto solo si está **centrado** (|pos| pequeño).
- **Suavidad**: penaliza cambios bruscos de comando y oscilación (flips de signo).
- **Búsqueda/Gap**: penaliza tiempo en gap y recompensa reacquisición.
- **Falso paralelo y Fork/Cross**: penaliza desviaciones laterales grandes.
- **Progreso**: suma por frames válidos centrados; ayuda a diferenciar genomas lentos.

Ajusta pesos en `fitness:` según tu pista real para maximizar tiempo total.
