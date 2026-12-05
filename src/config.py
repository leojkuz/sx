"""Configuración central, rutas, constantes y métrica Gini."""

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
SUBMISSIONS_DIR = ROOT / "submissions"
OOF_CACHE_DIR = ROOT / "oof_cache"

SEED = 42

ID_COL = "ID_REGISTRO"
DATE_COL = "FECHA"
TARGET_COL = "TARGET"
DROP_COLS = [ID_COL, DATE_COL, TARGET_COL]

CAT_COLS = [
    "PEOR_CALIFICACION_RCC_ULT12M",
    "GENERO",
    "ESTADO_CIVIL",
    "TIPO_VIVIENDA",
    "NIVEL_EDUCATIVO",
]

# El CSV viene exportado con "NA" literales para valores faltantes
NULL_VALS = ["NA", "NaN", "null", "NULL", ""]

# Cortes mensuales: Jul (28.4%) presenta ventana contaminada de 2 meses (solapa con Ago).
# May (18.2%), Jun (18.2%) y Ago (19.4%) son cortes limpios de 1 mes, igual que Test (Sep).
CLEAN_MONTHS = ("2025-05-31", "2025-06-30", "2025-08-31")
ANOMALY_MONTH = "2025-07-31"
VAL_MONTH_MAIN = "2025-08-31"
VAL_MONTH_EARLY = "2025-07-31"
TEST_MONTH = "2025-09-30"


def gini_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coeficiente de Gini normalizado: 2 * ROC_AUC - 1."""
    return float(2.0 * roc_auc_score(y_true, y_pred) - 1.0)


def load_raw_data() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Carga train, test y plantilla de envío en Polars respetando nulos 'NA'."""
    train = pl.read_csv(
        DATA_DIR / "entrenamiento.csv",
        null_values=NULL_VALS,
        infer_schema_length=50_000,
    )
    test = pl.read_csv(
        DATA_DIR / "prueba.csv",
        null_values=NULL_VALS,
        infer_schema_length=50_000,
    )
    sample_sub = pl.read_csv(
        DATA_DIR / "plantilla_envio.csv",
        null_values=NULL_VALS,
    )
    return train, test, sample_sub
