"""Configuración común de las 4 optimizaciones temporales con historia de hasta 16 minutos (8 pasos de tiempo).

EXPERIMENTO (variable de entorno, obligatoria):
  comb_t7t8   pérdida Comb V2.1, entrada X(t), X(t)-X(t-7), X(t-7)-X(t-8)              (9 canales)
  comb_kvar   pérdida Comb V2.1, entrada X(t), Δ1..Δk, k en {1..8} buscado en la Etapa A  (3(1+k) canales)
  ofi_t7t8    FACL oficial, entrada t7t8                                                 (9 canales)
  ofi_kvar    FACL oficial, entrada con k variable                                       (3(1+k) canales)

Datasets (Fase 6 de Datasets.ipynb, copiados de Serafin):
  ~/data/dataset_temporal_t7t8   9 canales
  ~/data/dataset_temporal_k8     27 canales: X(t), Δ1, ..., Δ8 con Δj = X(t-j+1) - X(t-j); con k se usan los
                                 primeros 3(1+k) canales (k = 2 es exactamente el dataset temporal de 9 canales).
"""
import os

K_MAX = 8
EXPERIMENTOS = ("comb_t7t8", "comb_kvar", "ofi_t7t8", "ofi_kvar")
EXP = os.environ.get("EXPERIMENTO", "")
if EXP not in EXPERIMENTOS:
    raise SystemExit(f"EXPERIMENTO tiene que ser uno de {EXPERIMENTOS} (es {EXP!r})")
PERDIDA, MODO = EXP.split("_")          # ('comb' | 'ofi', 't7t8' | 'kvar')
KVAR = MODO == "kvar"

_DIR_DATA = {"t7t8": "~/data/dataset_temporal_t7t8", "kvar": "~/data/dataset_temporal_k8"}
DATASET_DIR = os.path.expanduser(os.environ.get("DATASET_DIR", _DIR_DATA[MODO]))
N_CANALES_DATASET = 9 if MODO == "t7t8" else 3 * (1 + K_MAX)

# Nombre del modelo con la nomenclatura de la tesis
NOMBRE = {"comb_t7t8": "Temp_t7t8_Ext_Clip_U-Net_Comb_V2.1", "comb_kvar": "Temp_k8_Ext_Clip_U-Net_Comb_V2.1",
          "ofi_t7t8": "Temp_t7t8_Ext_Clip_U-Net_FACL_oficial", "ofi_kvar": "Temp_k8_Ext_Clip_U-Net_FACL_oficial"}[EXP]

RAIZ = os.path.expanduser(os.environ.get("RAIZ_T16", "~/lightning"))


def n_canales(k):
    """Canales de entrada del modelo: 9 en t7t8; 3(1+k) con k pasos hacia atrás."""
    if not KVAR:
        return 9
    assert k is not None and 1 <= int(k) <= K_MAX, f"k fuera de rango: {k}"
    return 3 * (1 + int(k))


def rutas(etapa):
    """Estudio, journal y carpeta de checkpoints de una etapa (las variables de entorno pisan los valores por defecto)."""
    etapa = etapa.upper()
    return dict(
        study=os.environ.get("STUDY_NAME", f"etapa_{etapa}_{NOMBRE}"),
        journal=os.environ.get("JOURNAL", os.path.join(RAIZ, "estudios", f"optuna_etapa_{etapa}_t16_{EXP}.log")),
        dir=os.environ.get("DIR_T16", os.path.join(RAIZ, f"etapa_{etapa}_t16_{EXP}")),
    )


def rutas_A():
    """Estudio y journal de la Etapa A (para arq_desde_A_t16.py, que corre con las variables de la B)."""
    return dict(study=os.environ.get("STUDY_NAME_A", f"etapa_A_{NOMBRE}"),
                journal=os.environ.get("JOURNAL_A", os.path.join(RAIZ, "estudios", f"optuna_etapa_A_t16_{EXP}.log")))


# Tope de ensayos, IGUAL para los 4 experimentos: el de la Temp Ext Clip U-Net FACL (A 134, B 108), que es el que ya
# se usó para la Ext Clip U-Net Comb V2.1. Cuentan los ensayos no fallidos (COMPLETE, PRUNED, RUNNING, WAITING): un
# ensayo cortado por el fin de un job (FAIL) y re-encolado no ocupa dos lugares.
TOPE = {"A": 134, "B": 108}


def tope(etapa):
    return int(os.environ.get("MAX_TRIALS", TOPE[etapa.upper()]))


ARQ_JSON = os.environ.get("ARQ_JSON", os.path.join(RAIZ, "estudios", f"arq_t16_{EXP}.json"))
