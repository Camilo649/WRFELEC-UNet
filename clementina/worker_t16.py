"""Un proceso de Optuna por tile para las optimizaciones de 16 minutos.
Uso: EXPERIMENTO=comb_t7t8|comb_kvar|ofi_t7t8|ofi_kvar ETAPA=A|B JOB_INDEX=0|1 N_STARTUP=... python worker_t16.py <i>

Sampler, pruner y semillas: los de cada protocolo, sin cambios.
  Comb (worker_comb.py)      A: TPE(n_startup 10, multivariate=False) + MedianPruner(10, 15 épocas de calentamiento)
                             B: TPE(n_startup 16, multivariate, constant_liar) + MedianPruner(16, 25 épocas)
                             semilla 42 + 1000*job + i
  FACL oficial               A: TPE(n_startup 16 = 2 x workers, multivariate, constant_liar) + MedianPruner(16, 60 %
  (worker_A/B_oficial.py)       de las épocas); semilla 42 + i
                             B: TPE(n_startup 36, multivariate, constant_liar), sin pruner; semilla 42 + i + 1000*job
Tope de ensayos: el MISMO para los 4 (exp_t16.TOPE: A 134, B 108). Si un job de 48 h no alcanza, el sbatch encadena
otro que retoma el mismo estudio (ver continuar_t16.py).
"""
import os, sys, warnings
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend

idx = int(sys.argv[1])
ETAPA = os.environ.get("ETAPA", "").upper()
assert ETAPA in ("A", "B"), f"ETAPA tiene que ser A o B (es {ETAPA!r})"
JOB = int(os.environ.get("JOB_INDEX", 0))
from exp_t16 import EXP, PERDIDA, rutas, tope    # noqa: E402

R = rutas(ETAPA)
TIMEOUT_S = float(os.environ.get("TIMEOUT_S", 46 * 3600))
try:
    N_STARTUP = int(os.environ["N_STARTUP"])
except KeyError:
    raise SystemExit("Falta N_STARTUP (la exporta el sbatch)")
os.makedirs(os.path.dirname(R["journal"]) or ".", exist_ok=True)
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

if PERDIDA == "comb":
    os.environ["ETAPA"] = ETAPA
    from objetivo_comb_t16 import objective      # noqa: E402
    seed = 42 + 1000 * JOB + idx
    if ETAPA == "A":
        sampler = optuna.samplers.TPESampler(n_startup_trials=N_STARTUP, multivariate=False, seed=seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP, n_warmup_steps=15)
    else:
        sampler = optuna.samplers.TPESampler(n_startup_trials=N_STARTUP, multivariate=True, constant_liar=True, seed=seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP, n_warmup_steps=25)
else:
    if ETAPA == "A":
        from objetivo_A_ofi_t16 import objective_arquitectura as objective, WARMUP_PRUNER_A   # noqa: E402
        sampler = optuna.samplers.TPESampler(seed=42 + idx, constant_liar=True, multivariate=True,
                                             n_startup_trials=N_STARTUP)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP, n_warmup_steps=WARMUP_PRUNER_A)
    else:
        from objetivo_B_ofi_t16 import objective_entrenamiento as objective   # noqa: E402
        sampler = optuna.samplers.TPESampler(seed=42 + idx + 1000 * JOB, constant_liar=True, multivariate=True,
                                             n_startup_trials=N_STARTUP)
        pruner = optuna.pruners.NopPruner()      # cronogramas distintos por trial: no son comparables


MAX_TRIALS = tope(ETAPA)


class TopeDeEnsayos:
    """Detiene este worker cuando el estudio ya tiene MAX_TRIALS ensayos no fallidos. 0 = sin tope."""
    def __init__(self, n):
        self.n = n

    def __call__(self, study, trial):
        if self.n and sum(t.state.name != "FAIL" for t in study.get_trials(deepcopy=False)) >= self.n:
            print(f"[worker] el estudio tiene >= {self.n} ensayos registrados: se detiene este worker.", flush=True)
            study.stop()


class CortarSiFallaSeguido:
    """Detiene ESTE worker si sus últimos 3 trials terminaron en FAIL (los podados no cuentan)."""
    def __init__(self, n=3):
        self.n, self.seguidos = n, 0

    def __call__(self, study, trial):
        if trial.state == optuna.trial.TrialState.FAIL:
            self.seguidos += 1
            if self.seguidos >= self.n:
                print(f"[worker] {self.seguidos} trials seguidos en FAIL: se detiene este worker.", flush=True)
                study.stop()
        else:
            self.seguidos = 0


study = optuna.create_study(study_name=R["study"], storage=JournalStorage(JournalFileBackend(R["journal"])),
                            direction="minimize", sampler=sampler, pruner=pruner, load_if_exists=True)
print(f"[worker_t16 {EXP} {ETAPA} j{JOB} w{idx}] estudio {R['study']} | journal {R['journal']} | "
      f"{type(sampler).__name__}(n_startup={N_STARTUP}, multivariate={getattr(sampler, '_multivariate', '?')}) | "
      f"{type(pruner).__name__}(n_startup={getattr(pruner, '_n_startup_trials', '-')}, "
      f"warmup={getattr(pruner, '_n_warmup_steps', '-')}) | timeout {TIMEOUT_S/3600:.1f} h | tope {MAX_TRIALS or 'no'}",
      flush=True)
study.optimize(objective, timeout=TIMEOUT_S, gc_after_trial=True, catch=(Exception,),
               callbacks=[CortarSiFallaSeguido(), TopeDeEnsayos(MAX_TRIALS)])
print(f"[worker_t16 {EXP} {ETAPA} j{JOB} w{idx}] terminó", flush=True)
