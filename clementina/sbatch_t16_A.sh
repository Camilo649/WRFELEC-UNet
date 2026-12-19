#!/bin/bash
#SBATCH --job-name=t16_A
#SBATCH --partition=gpunode
#SBATCH --nodes=1
#SBATCH --gres=gpu:intel_xt1550:4
#SBATCH --cpus-per-task=32
#SBATCH --time=48:00:00
#SBATCH --exclusive
#SBATCH --exclude=cn045,cn072,cn021,cn033
#SBATCH --output=logs/t16_A_%x_%j.log

# Etapa A (arquitectura, y k en *_kvar) de una optimización de 16 minutos. Protocolo de cada pérdida sin cambios:
#   comb_*: el de la Ext Clip U-Net Comb V2.1 (30 épocas con early stopping, N_STARTUP 10, tope 134 ensayos)
#   ofi_*:  el de la Etapa A de la FACL oficial (50 épocas fijas, N_STARTUP 16 = 2 x workers, poda al 60 %)
# Tope: el mismo para los 4 (134 ensayos, exp_t16.TOPE). Si un job de 48 h no llega, se encadena otro (hasta MAX_JOBS)
# y los jobs de la Etapa B que esperaban a este pasan a esperar al nuevo.
# Uso: sbatch --export=ALL,EXPERIMENTO=comb_t7t8 sbatch_t16_A.sh     (o todo junto con lanzar_t16.sh)

source ~/anaconda3/etc/profile.d/conda.sh
conda activate torch_xpu
cd ~/lightning
mkdir -p logs estudios
export PYTHONPATH=$PWD PYTHONUNBUFFERED=1
unset RAIZ_T16 MIN_COMPLETOS_A SUBSET SMOKE DEVICE STUDY_NAME JOURNAL DIR_T16 N_STARTUP TEST_BATCH TEST_ARQ EPOCAS_TRIAL_A WARMUP_FRAC LR MAX_TRIALS DATASET_DIR

case "$EXPERIMENTO" in
  comb_t7t8|comb_kvar) export N_STARTUP=10 ;;
  ofi_t7t8|ofi_kvar)   export N_STARTUP=16 ;;     # 2 x 8 workers, como la Etapa A oficial
  *) echo "ERROR: EXPERIMENTO inválido ('$EXPERIMENTO')" >&2; exit 1 ;;
esac
export ETAPA=A JOB_INDEX=0 EXPERIMENTO
export TIMEOUT_S=$((46*3600))
export NUM_WORKERS_DL=${NUM_WORKERS_DL:-0}

echo "job $SLURM_JOB_ID | $EXPERIMENTO | ETAPA=A | nodo $(hostname) | N_STARTUP=$N_STARTUP | NUM_WORKERS_DL=$NUM_WORKERS_DL"


# Continuación: si al terminar no se llegó al tope de ensayos, este job encadena otro igual (CONT+1) que retoma el
# mismo estudio; los ensayos cortados se re-encolan (y los que tienen resume.pt siguen desde su última época).
export CONT=${CONT:-0} MAX_JOBS=${MAX_JOBS:-4}
echo "continuación $CONT (máximo $MAX_JOBS jobs por etapa)"

# Nunca hay dos jobs de la Etapa A del mismo experimento a la vez: todo ensayo RUNNING es de un job anterior cortado
python limpiar_zombis_t16.py --min-inactivo 0 --sin-ajuste --aplicar || exit 1
if [ "$(python continuar_t16.py)" = "NO" ]; then echo "La Etapa A ya llegó al tope de ensayos: nada que hacer."; exit 0; fi

MIN_DEV=${MIN_DEV:-8}
NDEV=$(timeout -k 10 180 python -c "import torch; print(torch.xpu.device_count())" 2>/dev/null | tail -n 1)
echo "device_count: ${NDEV:-<sin respuesta>} (se requieren >= $MIN_DEV)"
if ! [[ "$NDEV" =~ ^[0-9]+$ ]] || [ "$NDEV" -lt "$MIN_DEV" ]; then
    echo "ERROR: dispositivos XPU insuficientes en $(hostname); se aborta." >&2; exit 1
fi

ZE_AFFINITY_MASK=0 TEST_ARQ=med timeout -k 10 1200 python test_t16.py
rc=$?
if [ $rc -ne 0 ]; then
    echo "ERROR: falló test_t16.py (código $rc); se aborta el job." >&2
    ps -eo pid,user,etime,pcpu,pmem,cmd --sort=-pcpu | head -15; exit 1
fi

for i in $(seq 0 $((NDEV-1))); do
    ZE_AFFINITY_MASK=$i OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/NDEV)) \
        timeout -k 60 $((47*3600 + 30*60)) python worker_t16.py $i > logs/t16_${EXPERIMENTO}_A_${SLURM_JOB_ID}_w$i.log 2>&1 &
done
wait     # los workers dejan de lanzar ensayos a las 46 h y se cortan a las 47,5 h: queda tiempo para lo que sigue

if [ "$(python continuar_t16.py)" = "SI" ]; then
    if [ $((CONT+1)) -lt $MAX_JOBS ]; then
        NUEVO=$(sbatch --parsable --job-name=$SLURM_JOB_NAME --export=ALL,EXPERIMENTO=$EXPERIMENTO,CONT=$((CONT+1)) sbatch_t16_A.sh)
        echo "Falta llegar al tope: se encadenó el job $NUEVO (continuación $((CONT+1)))"
        # los jobs B que esperaban a este pasan a esperar al nuevo
        for J in $(squeue -h -u "$USER" -t PD -o "%i %E" | awk -v d="afterany:${SLURM_JOB_ID}(" 'index($2, d) {print $1}'); do
            scontrol update JobId=$J Dependency=afterany:$NUEVO && echo "  el job $J (Etapa B) ahora espera a $NUEVO"
        done
    else
        echo "AVISO: no se llegó al tope pero ya se usaron $MAX_JOBS jobs: la Etapa B arranca con lo que hay."
    fi
fi
