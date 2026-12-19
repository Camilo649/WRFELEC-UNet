#!/bin/bash
# Lanza, para cada experimento pedido, su Etapa A y dos jobs de su Etapa B que arrancan recién cuando esa A terminó
# (afterany: A cierra por tiempo o por tope de ensayos). Si A no dejó ensayos completados suficientes,
# arq_desde_A_t16.py hace fallar los B en el arranque.
#   cd ~/lightning && bash lanzar_t16.sh                       # los 4
#   cd ~/lightning && bash lanzar_t16.sh comb_t7t8 ofi_t7t8    # algunos
cd ~/lightning || exit 1
mkdir -p logs
EXPS=("$@"); [ ${#EXPS[@]} -eq 0 ] && EXPS=(comb_t7t8 comb_kvar ofi_t7t8 ofi_kvar)
for E in "${EXPS[@]}"; do
  case "$E" in comb_t7t8|comb_kvar|ofi_t7t8|ofi_kvar) ;; *) echo "ERROR: experimento inválido '$E'" >&2; exit 1 ;; esac
  JA=$(sbatch --parsable --job-name=A_$E --export=ALL,EXPERIMENTO=$E sbatch_t16_A.sh) || exit 1
  JB0=$(sbatch --parsable --job-name=B0_$E --dependency=afterany:$JA --export=ALL,EXPERIMENTO=$E,JOB_INDEX=0 sbatch_t16_B.sh) || exit 1
  JB1=$(sbatch --parsable --job-name=B1_$E --dependency=afterany:$JA --export=ALL,EXPERIMENTO=$E,JOB_INDEX=1 sbatch_t16_B.sh) || exit 1
  echo "$E: A=$JA | B0=$JB0 | B1=$JB1 (dependen de A)"
done
squeue -u "$USER" -o "%.10i %.14j %.8T %.12M %.20E %R"
