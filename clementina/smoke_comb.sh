#!/bin/bash
#SBATCH --job-name=smoke_comb
#SBATCH --partition=testing
#SBATCH --nodes=1
#SBATCH --gres=gpu:intel_xt1550:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_comb_%j.log

# Prueba corta de la Comb en XPU: (0) memoria y pérdida con la arquitectura de la Comb V2 y lotes de 16 y 32;
# (1) Etapa A con dataset recortado, corte forzado (kill -9) y reanudación desde resume.pt; (2) arq_desde_A.py;
# (3) Etapa B con esa arquitectura; (4) chequeo de archivos y columnas. Uso:  sbatch smoke_comb.sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch_xpu
cd ~/lightning
mkdir -p logs estudios
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
unset DEVICE TEST_BATCH MAX_TRIALS
export DATASET_DIR=${DATASET_DIR_COMB:-$HOME/data/dataset_Camilo}
export SMOKE=1 SUBSET=480 N_STARTUP=2 JOB_INDEX=0 ZE_AFFINITY_MASK=0 OMP_NUM_THREADS=8
S=$PWD/smoke_comb; rm -rf "$S"; mkdir -p "$S"
export JOURNAL_A=$S/A.log ARQ_JSON=$S/arq.json MIN_COMPLETOS_A=1

echo "== Fase 0: memoria y pérdida (arquitectura de la Comb V2; lote 16 y 32) =="
for B in 16 32; do
  TEST_ARQ=med TEST_BATCH=$B timeout -k 10 900 python test_comb.py || { echo "ERROR: falló test_comb.py (lote $B)" >&2; exit 1; }
done

echo "== Fase 1: Etapa A; se mata el worker (kill -9) apenas guarda su primer checkpoint =="
export ETAPA=A STUDY_NAME=A_SMOKE JOURNAL=$S/A.log DIR_COMB=$S/etapa_A
TIMEOUT_S=600 python worker_comb.py 0 > logs/smoke_comb_A1.log 2>&1 &
PID=$!
for i in $(seq 1 150); do ls "$DIR_COMB"/trial_*/resume.pt >/dev/null 2>&1 && break; sleep 4; done
kill -9 $PID; wait $PID 2>/dev/null
python limpiar_zombis_comb.py --min-inactivo 0 --sin-ajuste --aplicar
echo "== Fase 1b: un worker nuevo retoma el trial y completa algunos más =="
TIMEOUT_S=150 MAX_TRIALS=4 python worker_comb.py 0 > logs/smoke_comb_A2.log 2>&1
grep -i "reanudado\|early\|ERROR\|OOM\|podado\|tope" logs/smoke_comb_A2.log | head

echo "== Fase 2: arquitectura desde la Etapa A =="
STUDY_NAME_A=A_SMOKE python arq_desde_A.py || { echo "ERROR: arq_desde_A.py" >&2; exit 1; }

echo "== Fase 3: Etapa B con esa arquitectura =="
export ETAPA=B STUDY_NAME=B_SMOKE JOURNAL=$S/B.log DIR_COMB=$S/etapa_B
TIMEOUT_S=60 MAX_TRIALS=2 python worker_comb.py 0 > logs/smoke_comb_B.log 2>&1
grep -i "Ep \|ERROR\|OOM\|tope" logs/smoke_comb_B.log | head -6

echo "== Chequeo =="
python - <<'PYEOF'
import os, csv, math, glob
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)
S = os.path.abspath("smoke_comb"); ok = lambda c: "OK " if c else "MAL"
for nombre, log in (("A_SMOKE", "A.log"), ("B_SMOKE", "B.log")):
    s = optuna.load_study(study_name=nombre, storage=JournalStorage(JournalFileBackend(os.path.join(S, log))))
    tr = s.get_trials(deepcopy=False)
    print(nombre, {k: sum(t.state.name == k for t in tr) for k in ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")})
    print(ok(any(t.state.name == "COMPLETE" for t in tr)), "hay ensayos completados")
    if nombre == "A_SMOKE":
        r = [t for t in tr if "resume_from" in t.user_attrs]
        print(ok(r and all(t.user_attrs.get("reanudado_desde_epoca", 0) >= 1 for t in r)), "ensayo re-encolado reanudado desde su checkpoint")
for d in glob.glob(os.path.join(S, "etapa_*", "trial_*")):
    fs = os.listdir(d)
    if "curva.csv" not in fs: continue
    f = list(csv.DictReader(open(os.path.join(d, "curva.csv"))))
    cols_ok = all(c in f[0] for c in ("val_loss", "val_wmse", "val_fal", "val_fcl", "q_wmse", "csi_media", "fss_u15_v3"))
    fin = all(math.isfinite(float(r[c])) for r in f for c in ("val_loss", "val_wmse", "csi_media", "fss_u15_v3"))
    print(ok(cols_ok and fin and "best.pt" in fs), os.path.relpath(d, S), "| archivos:", sorted(fs), "| épocas:", len(f), "(last.pt solo existe si el ensayo terminó)")
PYEOF
