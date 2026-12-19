"""¿Le falta a esta etapa llegar al tope de ensayos? Imprime SI o NO (y el conteo por stderr).
Terminados = COMPLETE + PRUNED. Lo usan los sbatch para decidir si encadenan otro job.
    EXPERIMENTO=... ETAPA=A|B python continuar_t16.py"""
import os, sys
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from exp_t16 import EXP, rutas, tope
optuna.logging.set_verbosity(optuna.logging.WARNING)
ETAPA = os.environ["ETAPA"].upper()
R = rutas(ETAPA)
if not os.path.exists(R["journal"]):
    print("SI"); sys.exit(0)
tr = optuna.load_study(study_name=R["study"], storage=JournalStorage(JournalFileBackend(R["journal"]))).get_trials(deepcopy=False)
hechos = sum(t.state.name in ("COMPLETE", "PRUNED") for t in tr)
print(f"[continuar_t16] {EXP} {ETAPA}: {hechos} ensayos terminados de {tope(ETAPA)} "
      f"({sum(t.state.name == 'COMPLETE' for t in tr)} completos)", file=sys.stderr)
print("SI" if hechos < tope(ETAPA) else "NO")
