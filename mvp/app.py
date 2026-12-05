"""MVP v0 en Streamlit — Data League 2026 (Reto 1: Propensión a Crédito).

Incluye:
- Agente 1: Copiloto Comercial (Simulador vs reglas típicas + Filtro de Riesgo + Ficha 360° TreeSHAP + Guion + CRM CSV + Chatbot IA).
- Agente 2: Analista Mensual "con manzanas" (Comparador 5 meses reales + Drift PSI + Carga de nuevo mes CSV + Chatbot IA).
- Respaldo Técnico: Validación Modelo 2 (AUC 0.7274), Equidad demográfica y Arquitectura mensual.

Ejecución desde la raíz del proyecto:
    streamlit run mvp/app.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from mvp.agents import (
    CHATBOT_GUIDELINES,
    ask_chatbot,
    explain_client_treeshap,
    generate_monthly_briefing,
    score_and_audit_uploaded_csv,
    simulate_campaign,
)
from src.config import ID_COL

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

st.set_page_config(
    page_title="CrediPulse IA · Copiloto de Cartera (Modelo 2)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo limpio corporativo bancario
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F2942;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 8px;
    }
    .kpi-card-teal { border-left-color: #147D73; }
    .kpi-card-amber { border-left-color: #D97706; }
    .kpi-card-red { border-left-color: #C0392B; }
    .kpi-label { font-size: 0.80rem; color: #475569; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-value { font-size: 1.55rem; color: #0F172A; font-weight: 700; margin: 2px 0; }
    .kpi-sub { font-size: 0.82rem; color: #64748B; }
    .pitch-box {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #147D73;
        border-radius: 8px;
        padding: 14px 16px;
        font-size: 0.96rem;
        color: #0F172A;
    }
    .alert-box {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-left: 4px solid #C0392B;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        color: #7F1D1D;
    }
    .brief-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "") -> None:
    cls = f"kpi-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _get_default_gemini_key() -> str:
    """Lee GEMINI_API_KEY de Streamlit Secrets (.streamlit/secrets.toml o Cloud) sin exponerla en código."""
    try:
        val = st.secrets.get("GEMINI_API_KEY", "")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


@st.cache_resource(show_spinner="Cargando artefactos del Modelo 2...")
def load_artifacts() -> dict:
    required = [
        "monthly_summary.parquet",
        "monthly_segments.parquet",
        "oof_deciles.parquet",
        "oof_gain_curve.parquet",
        "oof_fairness.parquet",
        "live_booster.txt",
        "live_meta.json",
    ]
    missing = [f for f in required if not (ARTIFACTS_DIR / f).exists()]
    if missing:
        st.error(
            f"Faltan artefactos en `{ARTIFACTS_DIR}`: {missing}. "
            "Ejecuta primero `python mvp/prepare_mvp_data.py` desde la raíz del proyecto."
        )
        st.stop()

    meta = json.loads((ARTIFACTS_DIR / "live_meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(ARTIFACTS_DIR / "live_booster.txt"))
    live_bundle = {**meta, "booster": booster}

    # Cartera individual: 1) disco local si existe; 2) URL privada en st.secrets; 3) carga en sesión
    portfolio_sep = None
    portfolio_source = "Pendiente de carga segura"
    local_pq = ARTIFACTS_DIR / "portfolio_sep.parquet"
    if local_pq.exists():
        portfolio_sep = pd.read_parquet(local_pq)
        portfolio_source = "Local (68,248 clientes)"
    else:
        secret_url = None
        try:
            secret_url = st.secrets.get("PORTFOLIO_URL", None)
        except Exception:
            secret_url = None
        if secret_url:
            try:
                resp = requests.get(str(secret_url), timeout=30)
                resp.raise_for_status()
                portfolio_sep = pd.read_parquet(io.BytesIO(resp.content))
                portfolio_source = "Bóveda privada (Secrets)"
            except Exception:
                portfolio_sep = None

    return {
        "portfolio_sep": portfolio_sep,
        "portfolio_source": portfolio_source,
        "monthly_summary": pd.read_parquet(ARTIFACTS_DIR / "monthly_summary.parquet"),
        "monthly_segments": pd.read_parquet(ARTIFACTS_DIR / "monthly_segments.parquet"),
        "oof_deciles": pd.read_parquet(ARTIFACTS_DIR / "oof_deciles.parquet"),
        "oof_gain_curve": pd.read_parquet(ARTIFACTS_DIR / "oof_gain_curve.parquet"),
        "oof_fairness": pd.read_parquet(ARTIFACTS_DIR / "oof_fairness.parquet"),
        "live_bundle": live_bundle,
    }


def render_chatbot_panel(
    chat_key: str,
    agent_context: str,
    quick_prompts: list[str],
    data: dict,
    provider: str,
    api_key: str,
    selected_month: str = "2025-09-30",
    selected_client_id: str | None = None,
) -> None:
    st.subheader(f"Chatbot IA · {agent_context}")
    st.caption(
        "Impulsado por Gemini 3.5 Flash Lite anclado a cifras reales de la cartera y el Modelo 2. "
        "Rechaza temas ajenos al negocio bancario y nunca envía datos personales crudos."
    )

    if chat_key not in st.session_state:
        st.session_state[chat_key] = [
            {
                "role": "assistant",
                "content": (
                    f"Hola, soy tu copiloto de **{agent_context}**. "
                    "Puedes hacerme preguntas libres de negocio (ej. *si solo tengo 3 asesores, ¿cómo organizo el mes?*), "
                    "pedir seguimiento sobre respuestas previas o consultar cualquier `ID_REGISTRO`."
                ),
                "engine": f"Listo ({provider if api_key and provider != 'local' else 'Motor Local'} · Guardrails activos)",
            }
        ]

    # Botones de preguntas rápidas para demo ágil
    cols_q = st.columns(len(quick_prompts))
    triggered_prompt = None
    for idx, q_text in enumerate(quick_prompts):
        if cols_q[idx].button(q_text, key=f"{chat_key}_qp_{idx}", use_container_width=True):
            triggered_prompt = q_text

    # Historial
    chat_box = st.container(height=360)
    with chat_box:
        for msg in st.session_state[chat_key]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("engine"):
                    st.caption(f"Motor: {msg['engine']}")

    user_input = st.chat_input(
        "Escribe tu pregunta libre sobre cartera, clientes, meses o estrategia...",
        key=f"{chat_key}_input",
    )
    final_query = triggered_prompt or user_input

    if final_query:
        st.session_state[chat_key].append({"role": "user", "content": final_query})
        spinner_msg = "Pensando con Gemini..." if (provider.startswith("gemini") and api_key) else "Calculando..."
        with st.spinner(spinner_msg):
            answer, engine_lbl = ask_chatbot(
                query=final_query,
                agent_context=agent_context,
                portfolio_sep=data["portfolio_sep"],
                monthly_df=data["monthly_summary"],
                oof_deciles=data["oof_deciles"],
                oof_fairness=data["oof_fairness"],
                live_bundle=data["live_bundle"],
                provider=provider,
                api_key=api_key,
                selected_month=selected_month,
                selected_client_id=selected_client_id,
                chat_history=st.session_state[chat_key],
            )
        st.session_state[chat_key].append({"role": "assistant", "content": answer, "engine": engine_lbl})
        st.rerun()


# ==============================================================================
# CARGA Y SIDEBAR
# ==============================================================================
data = load_artifacts()
portfolio_sep: pd.DataFrame | None = st.session_state.get("uploaded_portfolio_sep", data["portfolio_sep"])
monthly_summary: pd.DataFrame = data["monthly_summary"]
monthly_segments: pd.DataFrame = data["monthly_segments"]
oof_deciles: pd.DataFrame = data["oof_deciles"]
oof_gain_curve: pd.DataFrame = data["oof_gain_curve"]
oof_fairness: pd.DataFrame = data["oof_fairness"]
live_bundle: dict = data["live_bundle"]

with st.sidebar:
    st.markdown("## 🏦 CrediPulse IA")
    st.caption("MVP v0 · Data League 2026 (Reto 1)\nBase oficial: **Modelo 2 (OOF AUC 0.7274)**")
    st.divider()

    page = st.radio(
        "Módulo activo",
        [
            "Agente 1 · Copiloto Comercial",
            "Agente 2 · Analista Mensual",
            "Respaldo Técnico y Equidad",
        ],
        index=0,
    )

    st.divider()
    st.markdown("### Privacidad · Base de Clientes")
    if portfolio_sep is not None:
        st.success(f"Cartera activa: **{len(portfolio_sep):,} clientes** ({data['portfolio_source'] if 'uploaded_portfolio_sep' not in st.session_state else 'Sesión privada'})")
    else:
        st.warning("Modo Repo Público Seguro: sin datos individuales almacenados.")
        up_pq = st.file_uploader(
            "Cargar cartera privada (`portfolio_sep.parquet`)",
            type=["parquet"],
            help="Vive solo en la memoria temporal de tu sesión y nunca se guarda en GitHub.",
        )
        if up_pq is not None:
            st.session_state["uploaded_portfolio_sep"] = pd.read_parquet(up_pq)
            st.rerun()

    st.divider()
    st.markdown("### Configuración Chatbot IA")
    secret_gemini_key = _get_default_gemini_key()
    provider_map = {
        "Gemini 3.5 Flash Lite (Recomendado · rápido)": "gemini-3.5-flash-lite",
        "Gemini 3.5 Flash (Análisis profundo)": "gemini-3.5-flash",
        "Motor Local (Respaldo sin internet)": "local",
    }
    provider_label = st.selectbox(
        "Motor de respuesta",
        list(provider_map.keys()),
        index=0,
        help="Gemini 3.5 Flash Lite responde en ~1.8s con razonamiento real anclado al dossier del Modelo 2.",
    )
    provider = provider_map[provider_label]
    api_key = ""
    if provider.startswith("gemini"):
        if secret_gemini_key:
            api_key = secret_gemini_key
            st.success("🔑 API Key activa desde Streamlit Secrets")
            with st.expander("Usar otra API Key (opcional)"):
                override_key = st.text_input(
                    "Reemplazar temporalmente en esta sesión",
                    type="password",
                    placeholder="Dejar vacío para usar Secrets...",
                    key="override_gemini_key",
                )
                if override_key.strip():
                    api_key = override_key.strip()
        else:
            api_key = st.text_input(
                "API Key de Gemini",
                type="password",
                placeholder="Pega tu API key o configura GEMINI_API_KEY en Secrets...",
            )
            if not api_key:
                st.info("Sin API key en Secrets: responderá el Motor Local automáticamente.")

    with st.expander("Ver lineamientos (Guardrails IA)"):
        st.markdown(CHATBOT_GUIDELINES)

data_ctx = {**data, "portfolio_sep": portfolio_sep}


# ==============================================================================
# VISTA 1: AGENTE 1 · COPILOTO COMERCIAL
# ==============================================================================
if page == "Agente 1 · Copiloto Comercial":
    st.title("Agente 1 · Copiloto de Decisiones Comerciales")
    st.caption(
        "Cartera real de Septiembre 2025 (**68,248 clientes vigentes**). "
        "Traduce las probabilidades del **Modelo 2** en llamadas priorizadas, ofertas concretas y control de riesgo."
    )

    tab_sim, tab_asesor, tab_chat1 = st.tabs(
        [
            "1. Simulador de Campaña y CRM",
            "2. Asistente del Asesor (Ficha 360°)",
            "3. Chatbot IA Comercial",
        ]
    )

    if portfolio_sep is None:
        st.info(
            "🔒 **Modo Repo Público Seguro (0 datos de clientes en GitHub):** por confidencialidad y reglas de la competencia, "
            "los registros individuales no se almacenan en el repositorio público. Carga tu archivo local `portfolio_sep.parquet` "
            "(~10 MB, vive solo en la memoria de tu sesión) para activar el Simulador y la Ficha 360°. "
            "**Agente 2 (5 meses), Respaldo Técnico y el Chatbot agregado ya funcionan sin subir nada.**"
        )
        up_main = st.file_uploader(
            "Cargar cartera de Septiembre (`portfolio_sep.parquet`) en sesión privada",
            type=["parquet"],
            key="inline_pq_upload",
        )
        if up_main is not None:
            st.session_state["uploaded_portfolio_sep"] = pd.read_parquet(up_main)
            st.rerun()

    # --- SUBTAB 1.1: SIMULADOR ---
    with tab_sim:
        if portfolio_sep is None:
            st.warning("Carga `portfolio_sep.parquet` arriba (o en la barra lateral) para simular llamadas sobre los 68,248 clientes.")
        else:
            c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([1.4, 1.0, 1.0, 1.1])
            with c_ctrl1:
                n_calls = st.slider(
                    "Capacidad mensual de llamadas (clientes)",
                    min_value=2_000,
                    max_value=30_000,
                    value=13_650,
                    step=500,
                    help="13,650 equivale exactamente al Top 20% de la cartera de septiembre.",
                )
            with c_ctrl2:
                block_risk = st.toggle(
                    "Bloquear alertas de riesgo",
                    value=True,
                    help="Excluye automáticamente clientes con calificación != NORMAL o días de atraso > 0.",
                )
                capture_rate = st.slider("Tasa de cierre del banco (%)", 15, 60, 35, 5) / 100.0
            with c_ctrl3:
                avg_ticket = st.number_input("Ticket promedio (S/)", min_value=2_000, max_value=50_000, value=12_000, step=1_000)
                cost_call = st.number_input("Costo por contacto (S/)", min_value=2, max_value=50, value=12, step=2)
            with c_ctrl4:
                margin_pct = st.slider("Margen neto sobre desembolso (%)", 3, 15, 8, 1) / 100.0

            sim = simulate_campaign(
                portfolio_sep=portfolio_sep,
                gain_curve=oof_gain_curve,
                n_calls=n_calls,
                block_risk=block_risk,
                capture_rate=capture_rate,
                avg_ticket=float(avg_ticket),
                margin_pct=margin_pct,
                cost_per_call=float(cost_call),
            )

            # KPIs principales
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card(
                    "Oportunidades Esperadas (Modelo 2)",
                    f"{sim['exp_demand_m2']:,.0f}",
                    f"Tasa esperada {sim['conv_m2']:.1%} ({sim['lift_vs_azar']:.2f}x vs azar)",
                    accent="kpi-card-teal",
                )
            with k2:
                kpi_card(
                    "Ventaja vs Regla Clásica (Avance)",
                    f"+{sim['extra_demand_vs_avance']:,.0f} clientes",
                    f"Regla clásica solo lograría {sim['conv_avance']:.1%} ({sim['exp_demand_avance']:,.0f})",
                )
            with k3:
                kpi_card(
                    "Desembolso Estimado para el Banco",
                    f"S/ {sim['vol_m2_M']:,.1f} M",
                    f"~{sim['placed_m2']:,.0f} créditos colocados | ROI estimado: {sim['roi_m2']:.1f}x",
                    accent="kpi-card-amber",
                )
            with k4:
                kpi_card(
                    "Alertas de Riesgo Filtradas",
                    f"{sim['blocked_in_top']:,} clientes" if block_risk else "Filtro apagado",
                    "Excluidos antes de llamar (evita pérdida operativa)" if block_risk else "⚠️ Estás llamando a clientes con atraso/CPP",
                    accent="kpi-card-red",
                )

            # Gráficos comparativos lado a lado
            g1, g2 = st.columns([1.2, 1.0])
            with g1:
                comp_plot = pd.DataFrame(
                    {
                        "Estrategia": [
                            "Llamar al azar",
                            "Regla clásica (Avance cuotas)",
                            "Regla simple (Uso tarjeta)",
                            "Modelo 2 (Nuestro ensamble)",
                        ],
                        "Tasa esperada (%)": [
                            sim["conv_azar"] * 100,
                            sim["conv_avance"] * 100,
                            sim["conv_tarjeta"] * 100,
                            sim["conv_m2"] * 100,
                        ],
                        "Color": ["#94A3B8", "#64748B", "#D97706", "#147D73"],
                    }
                )
                fig_comp = px.bar(
                    comp_plot,
                    x="Tasa esperada (%)",
                    y="Estrategia",
                    orientation="h",
                    text=comp_plot["Tasa esperada (%)"].map(lambda v: f"{v:.1f}%"),
                    color="Estrategia",
                    color_discrete_sequence=comp_plot["Color"].tolist(),
                    title=f"Efectividad llamando a {n_calls:,} clientes ({sim['pct_coverage']:.1%} de cartera)",
                )
                fig_comp.update_layout(showlegend=False, height=340, margin=dict(l=10, r=20, t=45, b=10))
                fig_comp.update_traces(textposition="outside")
                st.plotly_chart(fig_comp, use_container_width=True)

            with g2:
                # Reparto de ofertas dentro de la campaña seleccionada
                offer_df = pd.DataFrame(
                    {
                        "Oferta": [
                            "Compra de Deuda (deuda afuera > 50%)",
                            "Renovación / Ampliación (cliente fiel)",
                        ],
                        "Clientes": [sim["n_compra_deuda"], sim["n_renovacion"]],
                    }
                )
                fig_pie = px.pie(
                    offer_df,
                    names="Oferta",
                    values="Clientes",
                    hole=0.52,
                    color_discrete_sequence=["#0F2942", "#147D73"],
                    title=f"Qué ofrecer a los {n_calls:,} clientes elegidos",
                )
                fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=-0.15))
                st.plotly_chart(fig_pie, use_container_width=True)

            st.info(
                f"**Lectura directa:** dentro de estos **{n_calls:,} clientes**, **{sim['n_compra_deuda']:,}** tienen más de la mitad "
                f"de su deuda en otros bancos (acumulan **S/ {sim['deuda_afuera_sel_M']:,.1f} millones** fuera de nuestra entidad → ofrecer **Compra de Deuda**) "
                f"y **{sim['n_renovacion']:,}** son clientes fieles listos para **Renovación**."
            )

            # Tabla exportable para CRM
            export_cols = [
                ID_COL,
                "score",
                "decil",
                "playbook",
                "INGRESO",
                "SALDO_VIGENTE",
                "deuda_otras_ent",
                "SOW_ENT",
                "MTOUSO_TARJETA_RCC",
                "TASA_MAXIMA_ACTUAL_ENT",
                "PEOR_CALIFICACION_RCC_ULT12M",
            ]
            sel_view = sim["selected_df"][export_cols].copy()
            sel_view["score"] = sel_view["score"].round(4)

            c_dl1, c_dl2 = st.columns([2, 1])
            with c_dl1:
                st.markdown(f"**Vista previa de la lista lista para CRM (Top 15 de {n_calls:,}):**")
            with c_dl2:
                csv_bytes = sel_view.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"⬇️ Descargar lista CRM ({n_calls:,} clientes .csv)",
                    data=csv_bytes,
                    file_name=f"campana_modelo2_top_{n_calls}.csv",
                    mime="text/csv",
                    use_container_width=True,
                    type="primary",
                )
            st.dataframe(sel_view.head(15), use_container_width=True, hide_index=True)

    # --- SUBTAB 1.2: ASISTENTE DEL ASESOR (FICHA 360°) ---
    with tab_asesor:
        if portfolio_sep is None:
            st.warning("Carga `portfolio_sep.parquet` arriba (o en la barra lateral) para abrir la Ficha 360° por cliente.")
        else:
            st.markdown("Selecciona un caso emblemático o escribe cualquier `ID_REGISTRO` de septiembre para obtener el diagnóstico en vivo.")

            # Ejemplos rápidos de cada cuadrante para demo en 1 clic
            ex_compra = str(portfolio_sep[portfolio_sep["playbook"] == "Compra de Deuda"].sort_values("score", ascending=False).iloc[0][ID_COL])
            ex_renov = str(portfolio_sep[portfolio_sep["playbook"] == "Renovación / Ampliación"].sort_values("score", ascending=False).iloc[0][ID_COL])
            ex_riesgo = str(portfolio_sep[portfolio_sep["playbook"] == "Bloqueo por Riesgo"].sort_values("score", ascending=False).iloc[0][ID_COL])
            ex_bajo = str(portfolio_sep[portfolio_sep["decil"] == 1].iloc[0][ID_COL])

            if "selected_cid" not in st.session_state:
                st.session_state["selected_cid"] = ex_compra

            b1, b2, b3, b4 = st.columns(4)
            if b1.button(f"🎯 Compra de Deuda ({ex_compra})", use_container_width=True):
                st.session_state["selected_cid"] = ex_compra
            if b2.button(f"🔄 Renovación Fiel ({ex_renov})", use_container_width=True):
                st.session_state["selected_cid"] = ex_renov
            if b3.button(f"⛔ Alerta de Riesgo ({ex_riesgo})", use_container_width=True):
                st.session_state["selected_cid"] = ex_riesgo
            if b4.button(f"📱 Baja Prioridad ({ex_bajo})", use_container_width=True):
                st.session_state["selected_cid"] = ex_bajo

            cid_input = st.text_input(
                "Buscar ID_REGISTRO específico (ej. DL1000777)",
                value=str(st.session_state["selected_cid"]),
            ).strip().upper()
            st.session_state["selected_cid"] = cid_input

            match_df = portfolio_sep[portfolio_sep[ID_COL].astype(str).str.upper() == cid_input]
            if match_df.empty:
                st.warning(f"El ID `{cid_input}` no existe en `prueba.csv`. Usa uno de los botones de arriba o un código válido (ej. `{ex_compra}`).")
            else:
                row = match_df.iloc[0]
                exp = explain_client_treeshap(row, live_bundle)

                accent_map = {"red": "kpi-card-red", "teal": "kpi-card-teal", "blue": "", "gray": ""}
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    kpi_card("Probabilidad Modelo 2", f"{row['score']:.1%}", f"Decil {int(row['decil'])} de 10", accent_map[exp["color"]])
                with m2:
                    kpi_card("Deuda en Otros Bancos", f"S/ {row['deuda_otras_ent']:,.0f}", f"SOW con nosotros: {row['SOW_ENT']:.1f}%")
                with m3:
                    kpi_card("Uso Tarjeta / Tasa Actual", f"S/ {row['MTOUSO_TARJETA_RCC'] if pd.notna(row['MTOUSO_TARJETA_RCC']) else 0:,.0f}", f"Tasa aquí: {row['TASA_MAXIMA_ACTUAL_ENT']:.1f}%")
                with m4:
                    kpi_card(
                        "Semáforo de Riesgo SBS",
                        "ALERTA" if row["alerta_riesgo"] else "SANO",
                        f"{row['PEOR_CALIFICACION_RCC_ULT12M']} | Atraso: {row['PEOR_ATRASO_RCC'] if pd.notna(row['PEOR_ATRASO_RCC']) else 0:.0f} días",
                        "kpi-card-red" if row["alerta_riesgo"] else "kpi-card-teal",
                    )

                st.markdown(f"### Decisión recomendada: {exp['accion']}")
                if exp["color"] == "red":
                    st.markdown(f'<div class="alert-box">{exp["resumen"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="brief-box">{exp["resumen"]}</div>', unsafe_allow_html=True)

                col_drv, col_pitch = st.columns([1.25, 1.0])
                with col_drv:
                    st.markdown("**¿Por qué el modelo le dio este puntaje? (Factores reales TreeSHAP)**")
                    drv_df = pd.DataFrame(exp["top_drivers"])
                    fig_shap = px.bar(
                        drv_df.iloc[::-1],
                        x="impacto",
                        y="nombre_simple",
                        orientation="h",
                        color="direccion",
                        color_discrete_map={"Sube propensión": "#147D73", "Baja propensión": "#C0392B"},
                        hover_data=["valor", "referencia"],
                    )
                    fig_shap.update_layout(
                        height=300,
                        xaxis_title="Impacto en probabilidad (log-odds)",
                        yaxis_title="",
                        margin=dict(l=10, r=10, t=10, b=10),
                        legend=dict(orientation="h", y=1.12),
                    )
                    st.plotly_chart(fig_shap, use_container_width=True)

                with col_pitch:
                    st.markdown("**Guion comercial sugerido para el asesor**")
                    st.markdown(f'<div class="pitch-box">{exp["guion"]}</div>', unsafe_allow_html=True)
                    st.markdown("**Detalle rápido del cliente:**")
                    for d in exp["top_drivers"][:4]:
                        ico = "🔺" if d["impacto"] > 0 else "🔻"
                        st.markdown(f"- {ico} **{d['nombre_simple']}:** `{d['valor']}`{d['referencia']}")

    # --- SUBTAB 1.3: CHATBOT IA COMERCIAL ---
    with tab_chat1:
        render_chatbot_panel(
            chat_key="chat_agent1",
            agent_context="Agente 1 (Copiloto Comercial)",
            quick_prompts=[
                "¿Por qué el Modelo 2 es mejor que las reglas típicas?",
                "¿Cuántos clientes sanos deben más de S/ 20,000 en otros bancos?",
                "¿Por qué bloqueamos 615 clientes por riesgo?",
                "Explícame el cliente seleccionado y dame su guion",
            ],
            data=data_ctx,
            provider=provider,
            api_key=api_key,
            selected_client_id=st.session_state.get("selected_cid", str(portfolio_sep.iloc[0][ID_COL]) if portfolio_sep is not None else None),
        )


# ==============================================================================
# VISTA 2: AGENTE 2 · ANALISTA MENSUAL ("CON MANZANAS")
# ==============================================================================
elif page == "Agente 2 · Analista Mensual":
    st.title("Agente 2 · Analista Mensual de Cartera")
    st.caption(
        "Monitorea automáticamente cómo cambia la cartera mes a mes (`May 2025` a `Sep 2025`), "
        "detecta alertas y traduce los cambios en lenguaje sencillo — además de auditar cualquier nuevo corte CSV."
    )

    tab_mes, tab_upload, tab_chat2 = st.tabs(
        [
            "1. Diagnóstico Mes a Mes (5 meses reales)",
            "2. Subir Nuevo Corte Mensual (CSV en vivo)",
            "3. Chatbot IA de Tendencias",
        ]
    )

    # --- SUBTAB 2.1: DIAGNÓSTICO MENSUAL ---
    with tab_mes:
        month_options = monthly_summary["fecha"].tolist()
        label_by_fecha = dict(zip(monthly_summary["fecha"], monthly_summary["mes_label"]))

        sel_fecha = st.select_slider(
            "Selecciona el mes a analizar",
            options=month_options,
            value="2025-09-30",
            format_func=lambda f: label_by_fecha[f],
        )
        brief = generate_monthly_briefing(sel_fecha, monthly_summary)
        cur = brief["row"]
        prev = brief["prev_row"]

        # Tarjetas KPI del mes
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            if pd.notna(cur["tasa_real_target"]):
                kpi_card(
                    "Tasa Real Observada",
                    f"{cur['tasa_real_target']:.1%}",
                    "Anomalía ventana 2m" if cur["es_anomalo"] else f"Modelo 2 AUC: {cur['auc_oof']:.4f}",
                    "kpi-card-red" if cur["es_anomalo"] else "kpi-card-teal",
                )
            else:
                kpi_card(
                    "Demanda Esperada (Octubre)",
                    f"{cur['creditos_esperados']:,.0f} créditos",
                    f"Prob. media Modelo 2: {cur['prob_media_m2']:.1%}",
                    "kpi-card-teal",
                )
        with m2:
            delta_sow = f"{cur['sow_med'] - prev['sow_med']:+.1f} pts vs mes previo" if prev is not None else "Mes inicial"
            kpi_card("Participación Nuestra (SOW)", f"{cur['sow_med']:.1f}%", delta_sow)
        with m3:
            kpi_card(
                "Deuda Afuera (Top Compra Deuda)",
                f"S/ {cur['deuda_afuera_compra_M']:,.1f} M",
                f"{int(cur['clientes_compra_deuda']):,} clientes sanos en riesgo de fuga",
                "kpi-card-amber",
            )
        with m4:
            psi_val = float(cur["psi_max"])
            psi_lbl = "Estable (<0.10)" if psi_val < 0.10 else ("Moderado" if psi_val < 0.20 else "Alto (>=0.20)")
            kpi_card(
                "Cambio de Cartera (PSI Máx)",
                f"{psi_val:.3f}",
                psi_lbl,
                "kpi-card-teal" if psi_val < 0.10 else "kpi-card-amber",
            )

        # Reporte automático "con manzanas"
        st.markdown(f"### {brief['titulo']} (explicado en lenguaje simple)")
        for alert in brief["alerts"]:
            st.markdown(f'<div class="alert-box">⚠️ {alert}</div>', unsafe_allow_html=True)

        bullets_html = "".join(f"<li>{b}</li>" for b in brief["bullets"])
        actions_html = "".join(f"<li>{a}</li>" for a in brief["actions"])
        st.markdown(
            f"""
            <div class="brief-box">
                <strong>Qué está pasando este mes:</strong>
                <ul>{bullets_html}</ul>
                <strong>Acciones recomendadas para el equipo comercial:</strong>
                <ul>{actions_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Dashboards de evolución mensual
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_ev = go.Figure()
            fig_ev.add_trace(
                go.Scatter(
                    x=monthly_summary["mes_label"],
                    y=monthly_summary["tasa_real_target"] * 100,
                    mode="lines+markers+text",
                    name="Tasa real observada (%)",
                    text=[f"{v*100:.1f}%" if pd.notna(v) else "" for v in monthly_summary["tasa_real_target"]],
                    textposition="top center",
                    line=dict(color="#C0392B", width=2.5),
                )
            )
            fig_ev.add_trace(
                go.Scatter(
                    x=monthly_summary["mes_label"],
                    y=monthly_summary["prob_media_m2"] * 100,
                    mode="lines+markers+text",
                    name="Probabilidad media Modelo 2 (%)",
                    text=[f"{v*100:.1f}%" for v in monthly_summary["prob_media_m2"]],
                    textposition="bottom center",
                    line=dict(color="#0F2942", width=2.5, dash="dash"),
                )
            )
            fig_ev.update_layout(
                title="Evolución Mensual: Tasa Real vs Pronóstico Modelo 2 (nótese Julio)",
                yaxis_title="Tasa (%)",
                height=340,
                margin=dict(l=10, r=10, t=45, b=10),
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_ev, use_container_width=True)

        with ch2:
            seg_top = monthly_segments[monthly_segments["playbook"] != "Canal Digital (Bajo Costo)"]
            fig_seg = px.bar(
                seg_top,
                x="mes_label",
                y="clientes",
                color="playbook",
                barmode="group",
                color_discrete_map={
                    "Compra de Deuda": "#0F2942",
                    "Renovación / Ampliación": "#147D73",
                    "Bloqueo por Riesgo": "#C0392B",
                },
                title="Evolución de los 3 Grupos Prioritarios del Top 20% por Mes",
            )
            fig_seg.update_layout(
                xaxis_title="",
                yaxis_title="Clientes",
                height=340,
                margin=dict(l=10, r=10, t=45, b=10),
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_seg, use_container_width=True)

        # Tabla resumen de indicadores mensuales
        with st.expander("Ver tabla completa de indicadores mes a mes"):
            disp_cols = [
                "mes_label",
                "clientes",
                "tasa_real_target",
                "prob_media_m2",
                "sow_med",
                "deuda_otras_med",
                "pct_con_tarjeta",
                "tasa_med",
                "pct_alerta_riesgo",
                "psi_max",
            ]
            st.dataframe(monthly_summary[disp_cols].round(4), use_container_width=True, hide_index=True)

    # --- SUBTAB 2.2: CARGA DE NUEVO MES EN VIVO ---
    with tab_upload:
        st.markdown(
            "Demostración de **escalabilidad mensual en producción**: sube un archivo `.csv` con el esquema oficial "
            "de un nuevo cierre mensual (por ejemplo octubre/noviembre) o usa la muestra de prueba incluida para "
            "puntuar en vivo y detectar cambios frente a septiembre."
        )
        sample_csv_path = ARTIFACTS_DIR / "sample_nuevo_mes.csv"
        col_u1, col_u2 = st.columns([2, 1])
        with col_u1:
            uploaded = st.file_uploader("Subir corte mensual (.csv)", type=["csv"])
        with col_u2:
            if sample_csv_path.exists():
                use_sample = st.button("⚡ Probar con muestra real (600 clientes)", use_container_width=True)
            else:
                use_sample = False
                st.caption("Sube cualquier CSV con el esquema oficial (`prueba.csv`) para puntuar en vivo.")

        target_source = uploaded if uploaded is not None else (sample_csv_path if use_sample else None)
        if target_source is not None:
            sep_ref_row = monthly_summary[monthly_summary["fecha"] == "2025-09-30"].iloc[0]
            with st.spinner("Validando esquema, puntuando clientes y auditando cambios vs Septiembre..."):
                audit = score_and_audit_uploaded_csv(target_source, live_bundle, portfolio_sep, ref_sep_row=sep_ref_row)
            if not audit["ok"]:
                st.error(audit["error"])
            else:
                st.success("Nuevo corte procesado y auditado correctamente.")
                st.markdown(f'<div class="brief-box">{audit["summary_text"]}</div>', unsafe_allow_html=True)
                prev_cols = [ID_COL, "score", "playbook", "INGRESO", "SALDO_VIGENTE", "deuda_otras_ent", "SOW_ENT", "PEOR_CALIFICACION_RCC_ULT12M"]
                show_cols = [c for c in prev_cols if c in audit["df"].columns]
                st.dataframe(audit["df"][show_cols].sort_values("score", ascending=False).head(20), use_container_width=True, hide_index=True)

    # --- SUBTAB 2.3: CHATBOT IA MENSUAL ---
    with tab_chat2:
        render_chatbot_panel(
            chat_key="chat_agent2",
            agent_context="Agente 2 (Analista Mensual)",
            quick_prompts=[
                "¿Qué cambió entre agosto y septiembre?",
                "¿Qué pasó con la anomalía de julio?",
                "Explícame los 4 cuadrantes de septiembre",
                "¿El modelo tiene algún sesgo por género o edad?",
            ],
            data=data_ctx,
            provider=provider,
            api_key=api_key,
            selected_month=sel_fecha,
        )


# ==============================================================================
# VISTA 3: RESPALDO TÉCNICO, EQUIDAD Y ESCALABILIDAD
# ==============================================================================
else:
    st.title("Respaldo Técnico · Modelo 2, Equidad y Escalabilidad")
    st.caption("Evidencia verificable para evaluación técnica de Semifinal y Gran Final.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("OOF ROC-AUC (Oficial)", "0.7274", "OOF Gini = 0.4549 | 5-fold GroupKFold", "kpi-card-teal")
    with k2:
        kpi_card("Arquitectura Modelo 2", "7 Modelos · 4 Familias", "3 LGBM + 2 XGB + LR + MLP (Logit fijo)")
    with k3:
        kpi_card("Features sin Fuga", "95 variables v2", "Ratios + Deltas t vs t-1 + RCC + target_t1 limpio")
    with k4:
        kpi_card("Tiempo Batch Mensual", "< 20 segundos", "Polars FE + scoring 68k clientes en producción", "kpi-card-amber")

    c1, c2 = st.columns(2)
    with c1:
        fig_gain = go.Figure()
        fig_gain.add_trace(go.Scatter(x=oof_gain_curve["pct_contactado"] * 100, y=oof_gain_curve["cap_modelo2"] * 100, name="Modelo 2 (AUC 0.7274)", line=dict(color="#0F2942", width=3)))
        fig_gain.add_trace(go.Scatter(x=oof_gain_curve["pct_contactado"] * 100, y=oof_gain_curve["cap_regla_tarjeta"] * 100, name="Regla Uso Tarjeta", line=dict(color="#D97706", width=2, dash="dashdot")))
        fig_gain.add_trace(go.Scatter(x=oof_gain_curve["pct_contactado"] * 100, y=oof_gain_curve["cap_regla_avance"] * 100, name="Regla Avance Cuotas", line=dict(color="#147D73", width=2, dash="dot")))
        fig_gain.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Azar", line=dict(color="#94A3B8", width=1.5, dash="dash")))
        fig_gain.update_layout(
            title="Curva de Ganancia Acumulada (Validación OOF Real: 204,205 filas)",
            xaxis_title="% de clientes contactados",
            yaxis_title="% de créditos capturados",
            height=360,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_gain, use_container_width=True)

    with c2:
        fig_cal = go.Figure()
        labels_d = [f"D{d}" for d in oof_deciles["decil"]]
        fig_cal.add_trace(go.Bar(x=labels_d, y=oof_deciles["tasa_real"] * 100, name="Tasa real observada (%)", marker_color="#0F2942"))
        fig_cal.add_trace(go.Bar(x=labels_d, y=oof_deciles["prob_modelo2"] * 100, name="Prob. predicha Modelo 2 (%)", marker_color="#60A5FA"))
        fig_cal.update_layout(
            title="Calibración Real por Decil (D10 convierte 12.4x más que D1)",
            barmode="group",
            yaxis_title="Tasa (%)",
            height=360,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("Auditoría de Equidad y Uso Responsable (Sin Sesgo Discriminatorio)")
    eq1, eq2 = st.columns([1.2, 1.0])
    with eq1:
        st.dataframe(
            oof_fairness.assign(
                tasa_real=lambda d: (d["tasa_real"] * 100).round(2).astype(str) + "%",
                prob_media=lambda d: (d["prob_media"] * 100).round(2).astype(str) + "%",
                pct_en_top20=lambda d: (d["pct_en_top20"] * 100).round(1).astype(str) + "%",
                auc=lambda d: d["auc"].round(4),
            ),
            use_container_width=True,
            hide_index=True,
        )
    with eq2:
        st.markdown(
            """
            <div class="brief-box">
                <strong>Plan de Operación Mensual en el Banco:</strong>
                <ol>
                    <li><strong>Día 1 de cada mes:</strong> ingesta automática del cierre RCC + cartera interna en Polars (~5 seg).</li>
                    <li><strong>Scoring batch (Modelo 2):</strong> genera probabilidades y verifica drift (PSI) contra el mes anterior.</li>
                    <li><strong>Filtro de Riesgo:</strong> bloquea automáticamente clientes con atrasos o calificación distinta a Normal.</li>
                    <li><strong>Integración CRM:</strong> exporta listas de Compra de Deuda y Renovación al call center + actualiza Copiloto del Asesor.</li>
                    <li><strong>Privacidad y Gobernanza:</strong> solo usa <code>ID_REGISTRO</code> anonimizado; cero PII enviada a APIs externas.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
