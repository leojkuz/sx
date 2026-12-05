"""Preparación de matrices de features e ingeniería de variables sin data leakage."""

from typing import Sequence

import pandas as pd
import polars as pl

from src.config import ANOMALY_MONTH, CAT_COLS, DATE_COL, DROP_COLS, TARGET_COL, VAL_MONTH_MAIN

# Columnas auxiliares internas usadas para construir el panel (nunca entran al modelo)
INTERNAL_PANEL_COLS = ("_dt", "_m_idx", "_dom", "_k_sf", "_k_desem", "_cid", "_dm")


def _safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    """División segura: devuelve null si el denominador es <= 0 o nulo."""
    return pl.when(den > 0).then(num / den).otherwise(None)


def add_credit_ratios(df: pl.DataFrame) -> pl.DataFrame:
    """Agrega 12 ratios y diferencias financieras clásicas de riesgo/propensión crediticia (Exp 1).

    Todas son transformaciones fila a fila (cero fuga entre splits) que capturan
    relaciones entre dos variables que un árbol de decisión aproxima mal con cortes ortogonales.
    """
    plazo_min_meses = pl.col("PLAZO_MESES_MIN_ORI") / 30.0

    return df.with_columns(
        # Apalancamiento sobre ingreso mensual
        _safe_div(pl.col("SALCAP_TOT_RCC"), pl.col("INGRESO")).alias("deuda_rcc_sobre_ingreso"),
        _safe_div(pl.col("SALDO_VIGENTE"), pl.col("INGRESO")).alias("saldo_ent_sobre_ingreso"),
        _safe_div(pl.col("MTOUSO_TARJETA_RCC"), pl.col("INGRESO")).alias("tarjeta_sobre_ingreso"),
        _safe_div(pl.col("PROM_INC_RCC_ULT60M"), pl.col("INGRESO")).alias("inc_rcc_sobre_ingreso"),
        # Composición de deuda en el sistema financiero
        _safe_div(pl.col("MTOUSO_TARJETA_RCC"), pl.col("SALCAP_TOT_RCC")).alias("pct_tarjeta_en_rcc"),
        _safe_div(pl.col("SALDO_CONSUMO_PROM_RCC_ULT3M"), pl.col("SALCAP_TOT_RCC")).alias("pct_consumo_en_rcc"),
        _safe_div(pl.col("SALDO_CONVENIO_PROM_RCC_ULT12M"), pl.col("SALCAP_TOT_RCC")).alias("pct_convenio_en_rcc"),
        (pl.col("SALCAP_TOT_RCC") - pl.col("SALDO_VIGENTE")).alias("deuda_otras_entidades"),
        # Ciclo, tasa y recurrencia en la entidad
        _safe_div(pl.col("SALDO_VIGENTE"), pl.col("MONTO_DESEMBOLSADO_ENT")).alias("ratio_saldo_vs_desembolsado"),
        _safe_div(pl.col("MESES_PENDIENTES_MAX"), plazo_min_meses).alias("pct_plazo_pendiente"),
        (pl.col("TASA_MAXIMA_ACTUAL_ENT") - pl.col("TASA_MIN_ENT")).alias("spread_tasa_actual_vs_min"),
        _safe_div(pl.col("NRO_DESEMBOLSOS_ENT_ULT60M"), pl.col("NRO_MESES_ACTIVO_ENT_ULT60M")).alias(
            "freq_desembolsos_ent"
        ),
    )


def add_capacity_ticket_features(df: pl.DataFrame) -> pl.DataFrame:
    """Agrega 11 features de capacidad de pago, tickets por tarjeta/entidad y madurez (Bloque A, +0.0009 CV)."""
    cuota_imp = _safe_div(pl.col("SALDO_VIGENTE"), pl.col("MESES_PENDIENTES_MAX"))
    return df.with_columns(
        _safe_div(cuota_imp, pl.col("INGRESO")).alias("cuota_implicita_sobre_ingreso"),
        _safe_div(pl.col("MTOUSO_TARJETA_RCC"), pl.col("NROENT_USO_TARJ_RCC")).alias("uso_prom_por_tarjeta"),
        _safe_div(pl.col("SALCAP_TOT_RCC"), pl.col("NROENT_TOT_RCC")).alias("deuda_prom_por_entidad_rcc"),
        _safe_div(pl.col("SALDO_CONSUMO_PROM_RCC_ULT3M"), pl.col("NROENT_DIR_CONSUMO_RCC_3M")).alias(
            "consumo_prom_por_ent_3m"
        ),
        _safe_div(pl.col("NROENT_DIR_CONSUMO_RCC_3M"), pl.col("NROENT_TOT_RCC")).alias("ratio_ent_consumo_sobre_tot"),
        _safe_div(pl.col("NROENT_USO_TARJ_RCC"), pl.col("NROENT_TOT_RCC")).alias("ratio_ent_tarj_sobre_tot"),
        _safe_div(pl.col("PROM_INC_RCC_ULT60M"), pl.col("SALCAP_TOT_RCC")).alias("velocidad_inc_sobre_deuda"),
        _safe_div(pl.col("MTOUSO_TARJETA_RCC"), pl.col("PROM_INC_RCC_ULT60M")).alias("tarjeta_sobre_inc_rcc"),
        _safe_div(pl.col("SALDO_CONSUMO_PROM_RCC_ULT3M"), pl.col("INGRESO")).alias("consumo_3m_sobre_ingreso"),
        _safe_div(pl.col("INGRESO"), pl.col("EDAD")).alias("ingreso_por_anio_vida"),
        _safe_div(pl.col("ANTIGÜEDAD_SF"), pl.col("EDAD") * 12.0).alias("antiguedad_sf_sobre_edad"),
    )


def add_client_id(df: pl.DataFrame) -> pl.DataFrame:
    """Reconstruye una llave interna de cliente (_cid) invirtiendo MONTHS_BETWEEN de Oracle.

    Nunca debe usarse _cid como feature del modelo; solo sirve para ordenar
    observaciones del mismo cliente en el tiempo y calcular deltas t vs t-1.
    """
    key_cols = ["_k_sf", "_k_desem", "GENERO", "INGRESO", "TIPO_VIVIENDA", "NIVEL_EDUCATIVO"]
    return (
        df.with_columns(pl.col(DATE_COL).str.to_date("%Y-%m-%d").alias("_dt"))
        .with_columns(
            ((pl.col("_dt").dt.year() - 2025) * 12 + pl.col("_dt").dt.month()).alias("_m_idx"),
            pl.col("_dt").dt.day().alias("_dom"),
        )
        .with_columns(
            (pl.col("_m_idx") - pl.col("ANTIGÜEDAD_SF")).alias("_k_sf"),
            # En Oracle MONTHS_BETWEEN(fin_mes, f_desem), meses de 30 vs 31 días difieren en 1/31 salvo fin de mes
            pl.when((pl.col("ANTIGUEDAD_PRIMER_DESEM_ENT") % 1).abs() < 1e-6)
            .then(pl.col("_m_idx") - pl.col("ANTIGUEDAD_PRIMER_DESEM_ENT"))
            .otherwise(pl.col("_m_idx") - pl.col("ANTIGUEDAD_PRIMER_DESEM_ENT") - (31 - pl.col("_dom")) / 31.0)
            .round(4)
            .alias("_k_desem"),
        )
        .with_columns(pl.struct(key_cols).hash().alias("_cid"))
    )


def add_panel_movement_features(df: pl.DataFrame) -> pl.DataFrame:
    """Agrega 9 variables estacionarias de movimiento comportamental (t vs t-1), SIN usar TARGET (Exp 2).

    Reglas anti-leakage y anti-shift:
    - Solo mira estrictamente hacia atrás (shift(1) con diferencia exacta de 1 mes).
    - En el primer corte del dataset (2025-05-31) no existe mes previo, por lo que
      presente_en_t1 queda en null (no en 0) para no confundirlo con clientes nuevos.
    """
    first_date = df[DATE_COL].min()

    def _lag1(col: str) -> pl.Expr:
        return pl.when(pl.col("_dm") == 1).then(pl.col(col).shift(1).over("_cid")).otherwise(None)

    panel = (
        add_client_id(df)
        .with_row_index("_orig_order")
        .sort(["_cid", "_m_idx"])
        .with_columns(pl.col("_m_idx").diff().over("_cid").alias("_dm"))
        .with_columns(
            _lag1("SALCAP_TOT_RCC").alias("_prev_rcc"),
            _lag1("SALDO_VIGENTE").alias("_prev_ent"),
            _lag1("MTOUSO_TARJETA_RCC").alias("_prev_tarj"),
            _lag1("NROENT_TOT_RCC").alias("_prev_nroent"),
            _lag1("SOW_ENT").alias("_prev_sow"),
            _lag1("AVANCE_MONTO_MAX").alias("_prev_avance"),
        )
        .with_columns(
            pl.when(pl.col(DATE_COL) == first_date)
            .then(None)
            .otherwise((pl.col("_dm") == 1).fill_null(False).cast(pl.Int8))
            .alias("presente_en_t1"),
            (pl.col("SALCAP_TOT_RCC") - pl.col("_prev_rcc")).alias("delta_saldo_rcc"),
            _safe_div(pl.col("SALCAP_TOT_RCC") - pl.col("_prev_rcc"), pl.col("_prev_rcc")).alias(
                "pct_delta_saldo_rcc"
            ),
            (pl.col("SALDO_VIGENTE") - pl.col("_prev_ent")).alias("delta_saldo_ent"),
            _safe_div(pl.col("SALDO_VIGENTE") - pl.col("_prev_ent"), pl.col("_prev_ent")).alias(
                "pct_delta_saldo_ent"
            ),
            (pl.col("MTOUSO_TARJETA_RCC") - pl.col("_prev_tarj")).alias("delta_tarjeta_rcc"),
            (pl.col("NROENT_TOT_RCC") - pl.col("_prev_nroent")).alias("delta_nroent_rcc"),
            (pl.col("SOW_ENT") - pl.col("_prev_sow")).alias("delta_sow_ent"),
            (pl.col("AVANCE_MONTO_MAX") - pl.col("_prev_avance")).alias("delta_avance_monto"),
        )
        .sort("_orig_order")
        .drop(
            [
                "_orig_order",
                *INTERNAL_PANEL_COLS,
                "_prev_rcc",
                "_prev_ent",
                "_prev_tarj",
                "_prev_nroent",
                "_prev_sow",
                "_prev_avance",
            ]
        )
    )
    return panel


def add_rcc_top_deltas_and_extensions(df: pl.DataFrame) -> pl.DataFrame:
    """Agrega Bloques C (+9) y E (+8): deltas t-1 de Top Drivers RCC y escala sobre PROM_INC_RCC_ULT60M.

    Requiere haber ejecutado previamente `add_credit_ratios` y `add_capacity_ticket_features`.
    Validadas en GroupKFold(5) + Plan 3c (+0.0019 OOF Gini acumulado sobre v1 limpio).
    """

    def _lag1(col: str) -> pl.Expr:
        return pl.when(pl.col("_dm") == 1).then(pl.col(col).shift(1).over("_cid")).otherwise(None)

    out = (
        add_client_id(df)
        .with_row_index("_orig_order")
        .sort(["_cid", "_m_idx"])
        .with_columns(pl.col("_m_idx").diff().over("_cid").alias("_dm"))
        .with_columns(
            _lag1("NROENT_DIR_CONSUMO_RCC_3M").alias("_p_ncons3m"),
            _lag1("RATIOSALDO_RCC_3M").alias("_p_rat3m"),
            _lag1("SALDO_CONSUMO_PROM_RCC_ULT3M").alias("_p_scons3m"),
            _lag1("MTOUSO_TARJETA_RCC").alias("_p_tarj2"),
            _lag1("tarjeta_sobre_ingreso").alias("_p_tarj_ing"),
            _lag1("NROENT_USO_TARJ_RCC").alias("_p_ntarj"),
            _lag1("PROM_INC_RCC_ULT60M").alias("_p_inc60"),
            _lag1("deuda_otras_entidades").alias("_p_otras"),
            _lag1("SALDO_CMAC_ENTRE_SALDOTOT").alias("_p_cmac"),
            _lag1("tarjeta_sobre_inc_rcc").alias("_p_tarj_inc"),
            _lag1("velocidad_inc_sobre_deuda").alias("_p_vel_inc"),
            _lag1("inc_rcc_sobre_ingreso").alias("_p_inc_ing"),
            _lag1("uso_prom_por_tarjeta").alias("_p_uso_tarj"),
        )
        .with_columns(
            # Bloque C: Deltas t vs t-1 sobre los Top Drivers RCC
            (pl.col("NROENT_DIR_CONSUMO_RCC_3M") - pl.col("_p_ncons3m")).alias("delta_nroent_consumo_3m"),
            (pl.col("RATIOSALDO_RCC_3M") - pl.col("_p_rat3m")).alias("delta_ratiosaldo_rcc_3m"),
            (pl.col("SALDO_CONSUMO_PROM_RCC_ULT3M") - pl.col("_p_scons3m")).alias("delta_saldo_consumo_3m"),
            _safe_div(pl.col("MTOUSO_TARJETA_RCC") - pl.col("_p_tarj2"), pl.col("_p_tarj2")).alias(
                "pct_delta_tarjeta_rcc"
            ),
            (pl.col("tarjeta_sobre_ingreso") - pl.col("_p_tarj_ing")).alias("delta_tarjeta_sobre_ingreso"),
            (pl.col("NROENT_USO_TARJ_RCC") - pl.col("_p_ntarj")).alias("delta_nroent_uso_tarj"),
            (pl.col("PROM_INC_RCC_ULT60M") - pl.col("_p_inc60")).alias("delta_prom_inc_rcc"),
            (pl.col("deuda_otras_entidades") - pl.col("_p_otras")).alias("delta_deuda_otras_ent"),
            (pl.col("SALDO_CMAC_ENTRE_SALDOTOT") - pl.col("_p_cmac")).alias("delta_cmac_share"),
            # Bloque E: Deltas de los 4 ratios estrella + escala normalizada sobre PROM_INC_RCC_ULT60M
            (pl.col("tarjeta_sobre_inc_rcc") - pl.col("_p_tarj_inc")).alias("delta_tarjeta_sobre_inc_rcc"),
            (pl.col("velocidad_inc_sobre_deuda") - pl.col("_p_vel_inc")).alias("delta_velocidad_inc_sobre_deuda"),
            (pl.col("inc_rcc_sobre_ingreso") - pl.col("_p_inc_ing")).alias("delta_inc_rcc_sobre_ingreso"),
            (pl.col("uso_prom_por_tarjeta") - pl.col("_p_uso_tarj")).alias("delta_uso_prom_por_tarjeta"),
            _safe_div(pl.col("SALDO_VIGENTE"), pl.col("PROM_INC_RCC_ULT60M")).alias("saldo_ent_sobre_inc_rcc"),
            _safe_div(pl.col("SALDO_CONSUMO_PROM_RCC_ULT3M"), pl.col("PROM_INC_RCC_ULT60M")).alias(
                "consumo_3m_sobre_inc_rcc"
            ),
            _safe_div(pl.col("deuda_otras_entidades"), pl.col("PROM_INC_RCC_ULT60M")).alias(
                "deuda_otras_sobre_inc_rcc"
            ),
            _safe_div(pl.col("MONTO_DESEMBOLSADO_ENT"), pl.col("PROM_INC_RCC_ULT60M")).alias(
                "monto_desem_sobre_inc_rcc"
            ),
        )
        .sort("_orig_order")
        .drop(
            [
                "_orig_order",
                *INTERNAL_PANEL_COLS,
                "_p_ncons3m",
                "_p_rat3m",
                "_p_scons3m",
                "_p_tarj2",
                "_p_tarj_ing",
                "_p_ntarj",
                "_p_inc60",
                "_p_otras",
                "_p_cmac",
                "_p_tarj_inc",
                "_p_vel_inc",
                "_p_inc_ing",
                "_p_uso_tarj",
            ]
        )
    )
    return out


def add_target_history_features(df: pl.DataFrame) -> pl.DataFrame:
    """Agrega 5 variables de historial de TARGET estrictamente pasadas (< mes actual).

    Garantías anti-leakage:
    - Deduplica por (_cid, _m_idx) descartando los escasos pares con colisión en el mismo mes
      para hacer imposible cualquier fuga intra-mes.
    - target_t1 y target_t2 se obtienen por join exacto en (_m_idx - 1) y (_m_idx - 2).
    - target_prev_last, target_prev_mean y target_prev_any usan únicamente meses
      estrictamente anteriores al corte actual (shift(1) sobre tabla deduplicada).
    - Funciona igual sobre train solo o sobre concat([train, test]) con TARGET=null en test.
    """
    base = add_client_id(df).with_row_index("_orig_order")

    # Tabla mensual única de clientes sin colisiones intra-mes (solo filas con TARGET observado)
    hist_obs = (
        base.filter(pl.col(TARGET_COL).is_not_null())
        .group_by(["_cid", "_m_idx"])
        .agg(
            pl.len().alias("_cnt"),
            pl.col(TARGET_COL).first().cast(pl.Float64).alias("_t_obs"),
        )
        .filter(pl.col("_cnt") == 1)
        .drop("_cnt")
    )

    # Joins exactos para t-1 y t-2 (100% libres de huecos o colisiones)
    t1_tbl = hist_obs.select(
        pl.col("_cid"),
        (pl.col("_m_idx") + 1).alias("_m_idx"),
        pl.col("_t_obs").alias("target_t1"),
    )
    t2_tbl = hist_obs.select(
        pl.col("_cid"),
        (pl.col("_m_idx") + 2).alias("_m_idx"),
        pl.col("_t_obs").alias("target_t2"),
    )

    # Estadísticas acumuladas estrictamente < _m_idx sobre todos los pares únicos (_cid, _m_idx)
    all_keys = base.select(["_cid", "_m_idx"]).unique().sort(["_cid", "_m_idx"])
    cum_tbl = (
        all_keys.join(hist_obs, on=["_cid", "_m_idx"], how="left")
        .sort(["_cid", "_m_idx"])
        .with_columns(
            # shift(1) garantiza que _t_obs del mes actual jamás entra en sus propias estadísticas
            pl.col("_t_obs").shift(1).over("_cid").alias("_t_prev_raw"),
        )
        .with_columns(
            pl.col("_t_prev_raw").forward_fill().over("_cid").alias("target_prev_last"),
            pl.col("_t_prev_raw").fill_null(0.0).cum_sum().over("_cid").alias("_sum_prev"),
            pl.col("_t_prev_raw").is_not_null().cast(pl.Int32).cum_sum().over("_cid").alias("_n_prev"),
        )
        .with_columns(
            pl.when(pl.col("_n_prev") > 0)
            .then(pl.col("_sum_prev") / pl.col("_n_prev"))
            .otherwise(None)
            .alias("target_prev_mean"),
            pl.when(pl.col("_n_prev") > 0)
            .then((pl.col("_sum_prev") > 0).cast(pl.Int8))
            .otherwise(None)
            .alias("target_prev_any"),
        )
        .select(["_cid", "_m_idx", "target_prev_last", "target_prev_mean", "target_prev_any"])
    )

    out = (
        base.join(t1_tbl, on=["_cid", "_m_idx"], how="left")
        .join(t2_tbl, on=["_cid", "_m_idx"], how="left")
        .join(cum_tbl, on=["_cid", "_m_idx"], how="left")
        .sort("_orig_order")
        .drop(["_orig_order", *[c for c in INTERNAL_PANEL_COLS if c in base.columns]])
    )
    return out


def build_feature_dataset(
    train_raw: pl.DataFrame,
    test_raw: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Construye el dataset oficial v2 (95 features validadas en CV) sin data leakage.

    Incluye: 47 crudas + 12 ratios (Exp1) + 7 deltas base (Exp2) + target_t1 limpio
    (enmascarado únicamente en 2025-08-31 donde t-1 era julio contaminado) +
    11 capacidad/tickets (Bloque A) + 9 deltas RCC (Bloque C) + 8 extensiones top (Bloque E).
    """
    tr_tag = train_raw.with_columns(pl.lit("train").alias("_src"))
    te_tag = test_raw.with_columns(
        pl.lit(None).cast(pl.Int64).alias(TARGET_COL),
        pl.lit("test").alias("_src"),
    ).select(tr_tag.columns)
    both = pl.concat([tr_tag, te_tag])

    both = add_credit_ratios(both)
    both = add_panel_movement_features(both).drop(["presente_en_t1", "delta_nroent_rcc"])
    both = add_target_history_features(both).drop(
        ["target_t2", "target_prev_last", "target_prev_mean", "target_prev_any"]
    )
    # Enmascarar target_t1 SOLO en Agosto (t-1 = Julio contaminado) para impedir fuga Jul->Ago
    both = both.with_columns(
        pl.when(pl.col(DATE_COL) == VAL_MONTH_MAIN)
        .then(None)
        .otherwise(pl.col("target_t1"))
        .alias("target_t1")
    )
    both = add_capacity_ticket_features(both)
    both = add_rcc_top_deltas_and_extensions(both)

    tr_out = both.filter(pl.col("_src") == "train").drop("_src")
    te_out = both.filter(pl.col("_src") == "test").drop(["_src", TARGET_COL])
    return tr_out, te_out


def build_baseline_matrices(
    df_train: pl.DataFrame,
    df_val: pl.DataFrame,
    extra_drop: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series | None, list[str]]:
    """Convierte splits de Polars a Pandas fijando categorías solo con df_train.

    Ajustar CategoricalDtype estrictamente sobre train garantiza cero fuga de
    categorías y consistencia de códigos internos para LightGBM.
    """
    excluded = set(DROP_COLS) | set(INTERNAL_PANEL_COLS) | set(extra_drop)
    feature_cols = [c for c in df_train.columns if c not in excluded]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]

    X_train = df_train.select(feature_cols).to_pandas()
    X_val = df_val.select(feature_cols).to_pandas()

    for col in cat_cols:
        categories = pd.Index(X_train[col].dropna().unique())
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        X_train[col] = X_train[col].astype(dtype)
        X_val[col] = X_val[col].astype(dtype)

    y_train = df_train[TARGET_COL].to_pandas().astype("int8")
    has_val_target = TARGET_COL in df_val.columns and df_val[TARGET_COL].null_count() == 0
    y_val = df_val[TARGET_COL].to_pandas().astype("int8") if has_val_target else None
    return X_train, y_train, X_val, y_val, cat_cols
