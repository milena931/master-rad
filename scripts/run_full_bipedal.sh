#!/usr/bin/env bash
# Celo treniranje BipedalWalker-v3 za 1, 4 i 8 procesa.
# RLlib, Ray, Dask, Ray+Dask, Joblib, PyTorch, Parsl, Charm4Py i Codon. Jedan run za drugim.
#
# Rezultati:
#   results/full_bipedal/*.json
#   results/full_bipedal/logs/*.log
#   results/full_bipedal/status.txt
#   results/full_bipedal/gifs/bipedalwalker/
#
# RLlib ide do 80 iteracija iz config/experiments.yaml (80 x 65536 koraka).
# Ray, Dask, Joblib, PyTorch, Parsl i Charm4Py staju i ranije, na 5M koraka ili nagradi 300.
# Codon uradi 80 iteracija istog koraka 32 x 2048.
#
# Pokretanje iz korena repozitorijuma:
#   bash scripts/run_full_bipedal.sh
#   bash scripts/run_full_bipedal.sh --short
#
# --short radi 1 iteraciju i 1 evaluacionu epizodu, za workere 1 i 4.
# Rezultati idu u results/short_bipedal, bez GIF-ova.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE="full"
OUT="$ROOT/results/full_bipedal"
PY="$ROOT/.venv/bin/python"
CODON="${HOME}/.codon/bin/codon"
CODON_BIN="/tmp/codon_bipedal_full"
CODON_ITERS=80
WORKERS=(1 4 8)
EVAL_N=10
MAX_ITER_ARGS=()
GIF_ARGS=(--gif)
CODON_GIF=1

if [[ "${1:-}" == "--short" || "${1:-}" == "--eval" ]]; then
    MODE="short"
    OUT="$ROOT/results/short_bipedal"
    CODON_BIN="/tmp/codon_bipedal_short"
    CODON_ITERS=1
    WORKERS=(1 4)
    EVAL_N=1
    MAX_ITER_ARGS=(--max-iterations 1)
    GIF_ARGS=()
    CODON_GIF=0
elif [[ -n "${1:-}" ]]; then
    echo "Nepoznat argument: $1"
    echo "Koristi: bash scripts/run_full_bipedal.sh [--short]"
    exit 1
fi

LOGS="$OUT/logs"
GIFS="$OUT/gifs/bipedalwalker"

mkdir -p "$LOGS" "$GIFS"
STATUS="$OUT/status.txt"
echo "start $(date -Is)" | tee "$STATUS"

export CODON_PYTHON="${CODON_PYTHON:-/usr/lib/x86_64-linux-gnu/libpython3.12.so}"
export PYTHONPATH="$ROOT/src:$ROOT/.venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"

run_logged() {
    local name="$1"
    shift
    echo "" | tee -a "$STATUS"
    echo "=== $name ===" | tee -a "$STATUS"
    "$@" 2>&1 | tee "$LOGS/${name}.log"
    local code="${PIPESTATUS[0]}"
    echo "$name exit $code" | tee -a "$STATUS"
}

save_codon_json() {
    local workers="$1"
    local log="$2"
    "$PY" - "$workers" "$log" "$OUT" <<'PY'
import json
import sys
from pathlib import Path

workers = int(sys.argv[1])
log = Path(sys.argv[2]).read_text(encoding="utf-8", errors="replace")
out_dir = Path(sys.argv[3])
rows = []
elapsed = 0.0
evaluation = None

for line in log.splitlines():
    parts = [part.strip() for part in line.split("|")]

    if len(parts) >= 6 and parts[0] == "eval":
        try:
            evaluation = {
                "n_episodes": 10,
                "mean_reward": float(parts[1]),
                "std_reward": float(parts[2]),
                "min_reward": float(parts[3]),
                "max_reward": float(parts[4]),
                "gif_path": parts[5],
            }
        except ValueError:
            pass
        continue

    if len(parts) < 8:
        continue

    try:
        iteration = int(parts[0])
        reward = float(parts[1])
        episodes = int(parts[2])
        throughput = float(parts[3])
        iter_sec = float(parts[4])
        rollout_sec = float(parts[5])
        update_sec = float(parts[6])
        approx_kl = float(parts[7])
    except ValueError:
        continue

    elapsed += iter_sec
    rows.append({
        "iteration": iteration,
        "episode_return_mean": reward,
        "episodes": episodes,
        "throughput_steps_per_sec": throughput,
        "iter_sec": iter_sec,
        "rollout_sec": rollout_sec,
        "update_sec": update_sec,
        "approx_kl": approx_kl,
        "elapsed_sec": round(elapsed, 2),
    })

if not rows:
    raise SystemExit(0)

rewards = [row["episode_return_mean"] for row in rows]
throughputs = [row["throughput_steps_per_sec"] for row in rows if row["throughput_steps_per_sec"] > 0]
data = {
    "framework": "codon",
    "env_id": "BipedalWalker-v3",
    "num_workers": workers,
    "duration_sec": round(elapsed, 2),
    "iterations": rows,
    "final_reward": rewards[-1],
    "best_reward": max(rewards),
    "avg_throughput_steps_per_sec": round(sum(throughputs) / len(throughputs), 1) if throughputs else 0.0,
}

if evaluation is not None:
    data["evaluation"] = evaluation
path = out_dir / f"codon_BipedalWalker-v3_w{workers}.json"
path.write_text(json.dumps(data, indent=2), encoding="utf-8")
print(path)
PY
}

echo "Rezim: $MODE"
echo "Izlaz: $OUT"
echo "GIF-ovi: $GIFS"
echo "Workeri: ${WORKERS[*]}"
echo "Iteracije: ${CODON_ITERS}, evaluacija: ${EVAL_N}"
echo "Redosled: RLlib, Ray, Dask, Ray+Dask, Joblib, PyTorch, Parsl i Charm4Py, zatim Codon."

for workers in "${WORKERS[@]}"; do

    run_logged "rllib_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "ray_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_ray \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "dask_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_dask \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "ray_dask_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_ray_dask \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "joblib_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_joblib \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "torch_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_torch \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "parsl_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_parsl \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

    run_logged "charm_w${workers}" \
        "$PY" -u src/run_experiments.py \
        --envs bipedalwalker \
        --algo ppo_charm \
        --workers "$workers" \
        "${GIF_ARGS[@]}" \
        --evaluate "$EVAL_N" \
        "${MAX_ITER_ARGS[@]}" \
        --output "$OUT"

done

if [[ ! -x "$CODON" ]]; then
    echo "codon nije na $CODON" | tee -a "$STATUS"
else
    echo "" | tee -a "$STATUS"
    echo "=== codon build ===" | tee -a "$STATUS"

    OPENBLAS_NUM_THREADS=1 "$CODON" build -release -o "$CODON_BIN" src/codon_bipedal_ppo.py \
        2>&1 | tee "$LOGS/codon_build.log"
    codon_build_code="${PIPESTATUS[0]}"

    if [[ "$codon_build_code" -eq 0 ]]; then
        echo "codon build exit 0" | tee -a "$STATUS"

        for workers in "${WORKERS[@]}"; do

            if [[ "$CODON_GIF" -eq 1 ]]; then
                run_logged "codon_w${workers}" \
                    env OPENBLAS_NUM_THREADS=1 CODON_GIF_DIR="$GIFS" "$CODON_BIN" "$workers" "$CODON_ITERS"
            else
                run_logged "codon_w${workers}" \
                    env OPENBLAS_NUM_THREADS=1 "$CODON_BIN" "$workers" "$CODON_ITERS"
            fi

            save_codon_json "$workers" "$LOGS/codon_w${workers}.log"
        done
    else
        echo "codon build exit $codon_build_code" | tee -a "$STATUS"
    fi
fi

echo "kraj $(date -Is)" | tee -a "$STATUS"
echo "Logovi: $LOGS"
echo "JSON:   $OUT"
