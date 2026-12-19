"""Marca como FAIL los trials RUNNING sin actividad (zombis de un job cortado) y los re-encola para que continúen desde
su resume.pt.   ETAPA=A|B python limpiar_zombis_comb.py [--aplicar] [--min-inactivo MIN] [--sin-ajuste]"""
import os, time, csv, argparse
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)
ap = argparse.ArgumentParser()
ap.add_argument("--min-inactivo", type=float, default=120)
ap.add_argument("--aplicar", action="store_true")
ap.add_argument("--sin-ajuste", action="store_true")
args = ap.parse_args()
ETAPA = os.environ.get("ETAPA", "B").upper()
STUDY = os.environ.get("STUDY_NAME", f"etapa_{ETAPA}_Ext_Clip_Comb_V21")
LOG = os.environ.get("JOURNAL", f"estudios/optuna_etapa_{ETAPA}_comb.log")
DIR = os.environ.get("DIR_COMB", os.path.expanduser(f"~/lightning/etapa_{ETAPA}_comb"))

def completo(p):       # ¿tiene todos los parámetros que suggest_* pide? (si no, no se puede re-encolar)
    if ETAPA == "B":
        return len(p) == 4   # lr, batch_size, max_prob, max_norm
    return "n_niveles" in p and len(p) == 2 + 2 * p["n_niveles"]

s = optuna.load_study(study_name=STUDY, storage=JournalStorage(JournalFileBackend(LOG)))
ahora, zomb = time.time(), 0
for t in s.get_trials(deepcopy=False):
    if t.state.name != "RUNNING":
        continue
    dir_id = int(t.user_attrs.get("dir_id", t.user_attrs.get("resume_from", t.number)))
    carpeta = os.path.join(DIR, f"trial_{dir_id:04d}")
    marcas = [t.datetime_start.timestamp()] if t.datetime_start else [0.0]
    for f in ("resume.pt", "curva.csv", "best.pt"):
        p = os.path.join(carpeta, f)
        if os.path.exists(p):
            marcas.append(os.path.getmtime(p))
    inactivo = (ahora - max(marcas)) / 60
    umbral = args.min_inactivo
    r_curva = os.path.join(carpeta, "curva.csv")
    if os.path.exists(r_curva) and not args.sin_ajuste:
        segs = [float(r["seg_epoca"]) for r in csv.DictReader(open(r_curva))]
        if segs:
            umbral = max(umbral, 3 * max(segs) / 60)
    estado = "ZOMBI" if inactivo > umbral else "vivo"
    print(f"trial {t.number:4d} | {estado:5s} | inactivo {inactivo:7.1f} min (umbral {umbral:.0f}) | "
          f"resume.pt: {'sí' if os.path.exists(os.path.join(carpeta, 'resume.pt')) else 'no'} | {t.params}")
    if estado == "ZOMBI":
        zomb += 1
        if args.aplicar:
            if completo(t.params):
                s.enqueue_trial(t.params, user_attrs={"resume_from": dir_id})
            s.tell(t.number, state=optuna.trial.TrialState.FAIL)
print("No hay zombis." if zomb == 0 else
      (f"\n{zomb} trial(s) pasados a FAIL y re-encolados." if args.aplicar else f"\n{zomb} zombi(s). Para aplicar: --aplicar"))
