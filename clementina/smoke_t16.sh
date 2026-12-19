#!/bin/bash
#SBATCH --job-name=smoke_t16
#SBATCH --partition=testing
#SBATCH --nodes=1
#SBATCH --gres=gpu:intel_xt1550:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --output=logs/smoke_t16_%j.log

# Prueba corta de las 4 optimizaciones de 16 minutos, en paralelo (una tile por experimento), con estudios y carpetas
# APARTE (smoke_t16/): (0) test_t16.py con el peor caso de la Etapa A (64 filtros, todos los canales) en lotes de 16 y 32;
# (1) Etapa A con pocas muestras y épocas; (2) arq_desde_A_t16.py; (3) Etapa B con esa arquitectura (y k); (4) chequeo.
# Uso:  sbatch smoke_t16.sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch_xpu
cd ~/lightning
mkdir -p logs
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
unset DEVICE TEST_BATCH TEST_ARQ MAX_TRIALS STUDY_NAME JOURNAL DIR_T16 ARQ_JSON DATASET_DIR
S=$PWD/smoke_t16; rm -rf "$S"; mkdir -p "$S"
export RAIZ_T16=$S SMOKE=1 SUBSET=96 N_STARTUP=2 JOB_INDEX=0 MIN_COMPLETOS_A=1 EPOCAS_TRIAL_A=2 WARMUP_FRAC=0
export NUM_WORKERS_DL=${NUM_WORKERS_DL:-0}

correr() {   # $1 = experimento, $2 = tile
  local E=$1 T=$2 L=logs/smoke_t16_${SLURM_JOB_ID}_$1.log
  export EXPERIMENTO=$E ZE_AFFINITY_MASK=$T OMP_NUM_THREADS=8
  {
    echo "===== $E (tile $T) ====="
    echo "== Fase 0: test_t16 (peor caso de la Etapa A) =="
    for B in 16 32; do
      SUBSET=0 TEST_ARQ=med TEST_BATCH=$B timeout -k 10 600 python test_t16.py || echo "ERROR: test_t16.py lote $B"
    done
    echo "== Fase 1: Etapa A =="
    ETAPA=A TIMEOUT_S=240 MAX_TRIALS=3 timeout -k 10 400 python worker_t16.py 0 2>&1 | grep -v "^\[I " | tail -n 25
    echo "== Fase 2: arquitectura desde la Etapa A =="
    python arq_desde_A_t16.py || echo "ERROR: arq_desde_A_t16.py"
    echo "== Fase 3: Etapa B =="
    ETAPA=B TIMEOUT_S=120 MAX_TRIALS=2 timeout -k 10 300 python worker_t16.py 0 2>&1 | grep -v "^\[I " | tail -n 15
    echo "== Fase 4: resumen =="
    ETAPA=A python resumen_t16.py 2>&1 | head -n 12
    ETAPA=B python resumen_t16.py 2>&1 | head -n 12
  } > $L 2>&1
}
correr comb_t7t8 0 &
correr comb_kvar 1 &
correr ofi_t7t8 2 &
correr ofi_kvar 3 &
wait

python - <<'PYEOF'
import os, csv, glob, json, math
S = os.environ["RAIZ_T16"]; ok = lambda c: "OK " if c else "MAL"
for e in ("comb_t7t8", "comb_kvar", "ofi_t7t8", "ofi_kvar"):
    j = os.path.join(S, "estudios", f"arq_t16_{e}.json")
    print(f"--- {e}")
    print(ok(os.path.exists(j)), "json de arquitectura:", json.load(open(j)) if os.path.exists(j) else "-")
    for d in sorted(glob.glob(os.path.join(S, f"etapa_*_t16_{e}", "trial_*"))):
        fs = sorted(os.listdir(d))
        f = list(csv.DictReader(open(os.path.join(d, "curva.csv")))) if "curva.csv" in fs else []
        fin = bool(f) and all(math.isfinite(float(r["val_loss"])) for r in f)
        print(ok(fin and "best.pt" in fs), os.path.relpath(d, S), "| épocas:", len(f), "|", fs)
PYEOF
for E in comb_t7t8 comb_kvar ofi_t7t8 ofi_kvar; do echo; cat logs/smoke_t16_${SLURM_JOB_ID}_$E.log; done
