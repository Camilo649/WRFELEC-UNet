#!/bin/bash
#SBATCH --job-name=t16_B
#SBATCH --partition=gpunode
#SBATCH --nodes=1
#SBATCH --gres=gpu:intel_xt1550:4
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --exclude=cn045,cn072,cn021,cn033
#SBATCH --output=logs/t16_B_%x_%j.log

# Etapa B (entrenamiento) de una optimización de 16 minutos: arquitectura y k del mejor ensayo de su Etapa A
# (arq_desde_A_t16.py). Dos jobs en paralelo sobre el mismo estudio, como antes. Protocolo de cada pérdida sin cambios:
#   comb_*: N_STARTUP 16, tope 108 ensayos        ofi_*: N_STARTUP 36, sin pruner, lo corta el tiempo
# Tope: el mismo para los 4 (108 ensayos, exp_t16.TOPE). Si al terminar no se llegó, cada job encadena otro con su
# mismo JOB_INDEX (hasta MAX_JOBS por JOB_INDEX).
# Uso: sbatch --export=ALL,EXPERIMENTO=comb_t7t8,JOB_INDEX=0 sbatch_t16_B.sh   (o con lanzar_t16.sh)

source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch_xpu
cd ~/lightning
mkdir -p logs estudios
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
unset RAIZ_T16 MIN_COMPLETOS_A SUBSET SMOKE DEVICE STUDY_NAME JOURNAL DIR_T16 N_STARTUP TEST_BATCH TEST_ARQ EPOCAS_TRIAL_A WARMUP_FRAC LR MAX_TRIALS DATASET_DIR

case "$EXPERIMENTO" in
  comb_t7t8|comb_kvar) export N_STARTUP=16 ;;
  ofi_t7t8|ofi_kvar)   export N_STARTUP=36 ;;
  *) echo "ERROR: EXPERIMENTO inválido ('$EXPERIMENTO')" >&2; exit 1 ;;
esac
export ETAPA=B EXPERIMENTO
export JOB_INDEX=${JOB_INDEX:-0}
if ! [[ "$JOB_INDEX" =~ ^[01]$ ]]; then echo "ERROR: JOB_INDEX tiene que ser 0 o 1 (es '$JOB_INDEX')" >&2; exit 1; fi
export TIMEOUT_S=$((46*3600))
export NUM_WORKERS_DL=${NUM_WORKERS_DL:-0}

echo "job $SLURM_JOB_ID | $EXPERIMENTO | ETAPA=B | JOB_INDEX=$JOB_INDEX | nodo $(hostname) | N_STARTUP=$N_STARTUP"

# Continuación: si al terminar no se llegó al tope de ensayos, este job encadena otro igual (CONT+1) que retoma el
# mismo estudio; los ensayos cortados se re-encolan (y los que tienen resume.pt siguen desde su última época).
export CONT=${CONT:-0} MAX_JOBS=${MAX_JOBS:-4}
echo "continuación $CONT (máximo $MAX_JOBS jobs por etapa)"
# El otro job B puede estar corriendo: solo se re-encolan los ensayos sin actividad (resume.pt/curva.csv sin tocar en
# más de 2 h o de 3 épocas, lo que sea mayor)
python limpiar_zombis_t16.py --aplicar || exit 1
if [ "$(python continuar_t16.py)" = "NO" ]; then echo "La Etapa B ya llegó al tope de ensayos: nada que hacer."; exit 0; fi

python arq_desde_A_t16.py || { echo "ERROR: no se pudo fijar la arquitectura desde la Etapa A; se aborta." >&2; exit 1; }

MIN_DEV=${MIN_DEV:-8}
NDEV=$(timeout -k 10 180 python -c "import torch; print(torch.xpu.device_count())" 2>/dev/null | tail -n 1)
echo "device_count: ${NDEV:-<sin respuesta>} (se requieren >= $MIN_DEV)"
if ! [[ "$NDEV" =~ ^[0-9]+$ ]] || [ "$NDEV" -lt "$MIN_DEV" ]; then
    echo "ERROR: dispositivos XPU insuficientes en $(hostname); se aborta." >&2; exit 1
fi

ZE_AFFINITY_MASK=0 TEST_BATCH=32 timeout -k 10 900 python test_t16.py
rc=$?
if [ $rc -ne 0 ]; then
    echo "ERROR: falló test_t16.py (código $rc); se aborta el job." >&2
    ps -eo pid,user,etime,pcpu,pmem,cmd --sort=-pcpu | head -15; exit 1
fi

for i in $(seq 0 $((NDEV-1))); do
    ZE_AFFINITY_MASK=$i OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/NDEV)) \
        timeout -k 60 $((47*3600 + 30*60)) python worker_t16.py $i > logs/t16_${EXPERIMENTO}_B_j${JOB_INDEX}_${SLURM_JOB_ID}_w$i.log 2>&1 &
done
wait

if [ "$(python continuar_t16.py)" = "SI" ]; then
    if [ $((CONT+1)) -lt $MAX_JOBS ]; then
        NUEVO=$(sbatch --parsable --job-name=$SLURM_JOB_NAME --export=ALL,EXPERIMENTO=$EXPERIMENTO,JOB_INDEX=$JOB_INDEX,CONT=$((CONT+1)) sbatch_t16_B.sh)
        echo "Falta llegar al tope: se encadenó el job $NUEVO (JOB_INDEX $JOB_INDEX, continuación $((CONT+1)))"
    else
        echo "AVISO: no se llegó al tope pero ya se usaron $MAX_JOBS jobs con JOB_INDEX $JOB_INDEX."
    fi
fi
