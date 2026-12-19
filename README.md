# WRFELEC-UNet

U-Nets que estiman la densidad de descargas eléctricas simulada por
WRF-ELEC (variable `LIGHTDENS`) a partir de tres variables de salida del
modelo WRF: reflectividad máxima de la columna (`MDBZ`), contenido de hielo
en la región de fase mixta y temperatura del tope de la nube. Los modelos se
entrenan con la función de pérdida FACL
([Yan et al., 2024](https://arxiv.org/abs/2410.23159)).

*U-Nets that estimate the lightning density simulated by WRF-ELEC from three
WRF output variables (maximum column reflectivity, ice content in the
mixed-phase region and cloud-top temperature), trained with the FACL loss.*

Este repositorio acompaña el Trabajo Especial de la Licenciatura en Ciencias
de la Computación (FAMAF, Universidad Nacional de Córdoba):

> Gutiérrez, C. (2026). *Estimación de la Actividad Eléctrica Simulada por
> WRF-ELEC a Partir de Variables del Modelo WRF Mediante Redes Neuronales
> Convolucionales*. Director: Dra. Melina Yasmín Luque.

## Modelos incluidos

Los nombres siguen la nomenclatura de la tesis (Capítulo 5, sección
*Nomenclatura*): *Temp* = entrada temporal, *Ext* = conjunto de datos
extendido, *Clip* = `LIGHTDENS` restringido a 150.

| Modelo | Carpeta | Parámetros | Épocas (mejor) |
|---|---|---|---|
| Ext U-Net Comb V2.1 | `results/ext_u-net_comb_v2.1` | 8.113.665 | 37 (17) |
| Ext Clip U-Net FACL | `results/ext_clip_u-net_facl` | 9.555.457 | 140 (8) |
| Ext Clip U-Net Comb V2.1 | `results/ext_clip_u-net_comb_v2.1` | 2.307.329 | 28 (13) |
| Temp Ext Clip U-Net FACL | `results/temp_ext_clip_u-net_facl` | 5.410.241 | 60 (47) |
| **Temp Ext Clip U-Net Comb V2.1** (mejor modelo) | `results/temp_ext_clip_u-net_comb_v2.1` | 7.786.369 | 41 (26) |

La Ext Clip U-Net FACL, la Ext Clip U-Net Comb V2.1, la Temp Ext Clip U-Net FACL
y la Temp Ext Clip U-Net Comb V2.1 son los que se analizan en el capítulo de
resultados. La Temp Ext Clip U-Net Comb V2.1 es el mejor modelo de la tesis
(CSI 0,67, sesgo prácticamente nulo y 101 % de la actividad total simulada): recibe
las tres variables en el paso de tiempo actual y sus diferencias con los dos pasos
previos (k = 2, 9 canales) y se entrena con la Comb V2.1. Salió de la optimización
`comb_kvar` (historia variable, k de 1 a 8) de las cuatro búsquedas con ventanas
temporales de hasta 16 minutos (`t7t8` y `kvar`, cada una con la FACL oficial y con
la Comb V2.1); `results/temp_ext_clip_u-net_comb_v2.1/optuna/` guarda los resúmenes
de las cuatro búsquedas y `comparativo/`, las tablas con las que se armó el capítulo
de resultados. La Comb V2.1 se evalúa con
los pesos de su mejor época (la 13, ensayo 92 de su Fase 2); `metricas/` incluye
además las métricas por muestra, la matriz de FSS y el SSIM por ventana en CSV.
Para la Ext Clip U-Net FACL, `ultima_epoca` es la época evaluada en la tesis
(la 140) y `mejor_epoca_Lval` corresponde a la época de menor pérdida de
validación (la 8).

`results/adicionales/` contiene un modelo que no se discute en la tesis:
la Temp Ext Clip U-Net FACL entrenada con la FACL de Juan (pérdida de
validación ½FAL + ½FCL), usada para la comparación de las búsquedas de
hiperparámetros.

## Contenido

```
modulos/     tormentaDataset.py (Dataset de PyTorch usado por los notebooks)
notebooks/   Datasets, entrenamientos y optimizaciones (sin outputs)
figuras/     Scripts que generan las figuras y tablas de la tesis
results/
  <modelo>/
    historial_entrenamiento.txt   pérdidas por época
    curva_error.png               curvas de pérdida
    metricas/                     MSE, RMSE, MAE, SSIM, POD, FAR, CSI, FSS, residuos
    distribucion_curvas/          distribución real vs. estimada
    animaciones/                  reconstrucciones de 4 tormentas (MP4)
```

Las cuatro tormentas animadas son las de los días 14/12/2018, 29/01/2019,
09/02/2019 y 04/03/2019.

## Notebooks

| Notebook | Contenido |
|---|---|
| `Datasets` | Análisis, filtrado y construcción de los datasets (Fases 1 a 5, incluido el temporal) |
| `Pruebas` | Bob, Baseline, U-Net y variantes con MSE/WMSE (conjunto inicial) |
| `Entrenamiento_U-Net_Comb_V1` | U-Net Comb V1 y V1.1 (pérdida híbrida, conjunto inicial) |
| `Entrenamiento_U-Net_Comb_V2_AvgPool` | U-Net Comb V2 con la prueba de *average pooling* |
| `Entrenamiento_U-Net_Fer-Net` | Esquemas de ponderación asimétrica de la FACL (Fer-Net, Net-Fer) |
| `Entrenamiento_Ext_U-Net_Comb_V2.1` | Ext U-Net Comb V2.1: entrenamiento, importancia de variables y optimización |
| `Entrenamiento_Ext_Clip_U-Net_FACL` | Ext Clip U-Net FACL: entrenamiento, importancia de variables y optimización |
| `Entrenamiento_Temp_Ext_Clip_U-Net_FACL` | Temp Ext Clip U-Net FACL (último modelo) |
| `Entrenamiento_Ext_Clip_U-Net_Comb_V2.1` | Ext Clip U-Net Comb V2.1: evaluación del mejor ensayo de su optimización |
| `Graficas` | Figuras de la tesis |
| `auxiliares/` | Preliminares (`modelos_preliminares`, en Keras), exploración de un `wrfout`, validación de las simulaciones nuevas y lectura de los estudios de Optuna |

Los notebooks se ejecutaron en el JupyterHub del CCAD. Los dos últimos
modelos (Ext Clip U-Net FACL y Temp Ext Clip U-Net FACL) se entrenaron y
optimizaron en el clúster Clementina con los scripts de `clementina/`
(también la Ext Clip U-Net Comb V2.1 y la Temp Ext Clip U-Net Comb V2.1)
(trabajos de Slurm); los notebooks `Ext_Clip` y `Temp_Ext_Clip` documentan su diseño y
análisis.

## Scripts de Clementina

`clementina/` contiene el código con el que se hicieron las búsquedas de
hiperparámetros (Optuna, etapas A y B) y los entrenamientos finales en el clúster
Clementina (GPU Intel Data Center Max, entorno `torch_xpu`, trabajos de Slurm):
`datos.py`, `modelo.py`, las funciones de pérdida (`facl_oficial.py`,
`perdida_comb.py`), `objetivo_*.py`, `worker_*.py`, `train_*.py` y los
`sbatch_*.sh`. La optimización de la Ext Clip U-Net Comb V2.1 usa
`objetivo_comb.py`, `worker_comb.py` y `lanzar_comb.sh`, y
`exportar_checkpoint_comb.py` convierte su mejor ensayo al formato del notebook.
Las cuatro optimizaciones con ventanas temporales de hasta 16 minutos (entre ellas
la de la Temp Ext Clip U-Net Comb V2.1) usan los scripts con sufijo `_t16`
(`exp_t16.py` define los experimentos, `datos_t16.py` arma la entrada temporal,
`objetivo_comb_t16.py` y `objetivo_*_ofi_t16.py` son los objetivos de Optuna y
`exportar_t16.py` exporta los mejores ensayos); `notebooks/evaluar_t16.py` evalúa
en el JupyterHub del CCAD los mejores ensayos con los mismos análisis de la tesis. Los sufijos `_oficial` y `_temporal` indican la FACL de Yan et al.
con el MAE normalizado como criterio de validación y el conjunto temporal,
respectivamente.

## Pesos

`pesos/ext_clip_u-net_facl_trial39.pth`: Ext Clip U-Net FACL (ensayo 39 de la
Fase 2, 9.555.457 parámetros, 140 épocas). Contiene `model_state_dict` (pesos de
la última época, la 140, que es la evaluada en la tesis), `historial` (L_val, FAL,
FCL, probabilidad de usar la FCL, tasa de aprendizaje y segundos por época; la
mejor época según L_val es la 8, con 0,0467) y los hiperparámetros. Se carga con
`torch.load(..., weights_only=True)` y la arquitectura de `clementina/modelo.py`.
`pesos/ext_clip_u-net_facl_trial39_epoca8.pth` guarda los pesos de la época 8
(entrenando solo las primeras 8 épocas con las mismas semillas, hiperparámetros
y cronograma de 140 épocas), para comparar con la 140.

`pesos/temp_ext_clip_u-net_facl_best_epoca47.pt`, `..._last_epoca60.pt` y
`..._curva.csv`: Temp Ext Clip U-Net FACL (ensayo 100 de la búsqueda
`etapa_B_oficial`, 5.410.241 parámetros). `best` es la época 47 (la evaluada
en la tesis, MAE normalizado de validación 0,00587) y `last`, la 60. Cada `.pt`
guarda `modelo` (pesos) y las métricas de validación de esa época; se carga con
`torch.load(..., weights_only=True)`. La arquitectura se reconstruye con
`clementina/modelo.py` y los hiperparámetros del ensayo 100.

`pesos/temp_ext_clip_u-net_comb_v2.1_best_epoca26.pt`: Temp Ext Clip U-Net Comb
V2.1 (ensayo 81 de la etapa B de `comb_kvar`, arquitectura del ensayo 88 de la
etapa A, 7.786.369 parámetros, 9 canales de entrada). Pesos de la época 26, la de
menor pérdida de validación (39,79) y la evaluada en la tesis. Guarda `modelo`
(pesos) y las métricas de validación de esa época; la arquitectura se reconstruye
con `clementina/modelo.py` y `results/temp_ext_clip_u-net_comb_v2.1/modelo.json`.

## Hiperparámetros de los modelos optimizados de las dos últimas etapas

| | Ext Clip U-Net FACL | Ext Clip U-Net Comb V2.1 | Temp Ext Clip U-Net FACL | Temp Ext Clip U-Net Comb V2.1 |
|---|---|---|---|---|
| Ensayo de la etapa A (arquitectura) | 106 | 98 | 118 | 88 (k = 2) |
| Niveles / filtros | 3 / 64, 128, 256 | 3 / 32, 64, 128 | 3 / 32, 64, 128 | 3 / 64, 128, 256 |
| Tamaños de kernel | 5, 5, 3 | 3, 5, 3 | 5, 5, 5 | 3, 3, 3 |
| Dropout por nivel | 0,03, 0,08, 0,26 | 0,01, 0,16, 0,24 | 0,08, 0,06, 0,20 | 0,11, 0,01, 0,26 |
| Ensayo de la etapa B (entrenamiento) | 39 | 92 | 100 | 81 |
| Tasa de aprendizaje inicial | 1,22·10⁻⁴ | 9,93·10⁻⁵ | 5,99·10⁻⁴ (0,000599407) | 7,87·10⁻⁵ |
| Tamaño de lote | 8 | 8 | 8 | 32 |
| Parámetros de la pérdida | α = 0,189 | MAX_PROB = 0,784, w+ = 17,53, rampa de 60 épocas | α = 0,229 (0,229207) | MAX_PROB = 0,504, w+ = 17,53, rampa de 60 épocas |
| Recorte de gradientes (max_norm) | | 56,1 | | 64,3 |
| Épocas | 140 | hasta 150, *early stopping* (paciencia 15): 28 | 60 | hasta 150, *early stopping* (paciencia 15): 41 |
| Criterio de validación | L_val = ½FAL + ½FCL | (WMSE + √HW·FAL + √HW·FCL)/3 | MAE normalizado | (WMSE + √HW·FAL + √HW·FCL)/3 |
| Época evaluada | 140 | 13 | 47 | 26 |

El ensayo 100 de la búsqueda `etapa_B_oficial` terminó con pérdida de
validación 0,005871 (época 47), 5.410.241 parámetros y 67.500 pasos de
entrenamiento.

## Datos

El conjunto de datos (salidas de las simulaciones WRF y WRF-ELEC, 23 días de
tormenta sobre la provincia de Córdoba, resolución horizontal de 2 km y una
salida cada 2 minutos) no está incluido por su tamaño. Su construcción se
describe en `notebooks/Datasets.ipynb` y en el Capítulo 4 de la tesis.

## Reproducibilidad

- Notebooks: Python 3.12, PyTorch 2.6.0 con CUDA 12.4 (`requirements.txt`). Scripts de Clementina: entorno
  `torch_xpu` (PyTorch para GPU Intel).
- Los notebooks conservan rutas de la máquina donde se entrenaron
  (`/home/gcamilo/...`, `drive/MyDrive/...`): hay que ajustarlas.
- Los notebooks esperan la estructura `../dataset`, `../modelos`, `../estudios`, etc.
  relativa a `notebooks/`, y usan `modulos/tormentaDataset.py`.
- Los notebooks de `auxiliares/modelos_preliminares` usan TensorFlow/Keras; el
  resto, PyTorch.

## Licencia

Código: [MIT](LICENSE). Resultados (figuras, métricas, animaciones y
tablas): [CC BY-NC 4.0](LICENSE-results.md), igual que la tesis.

## Cita

Ver `CITATION.cff`.
