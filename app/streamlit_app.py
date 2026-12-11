"""BA Property Radar: public demo (Streamlit Community Cloud).

Reads the public Supabase project with its read-only key. LLM keys, if any, come from Streamlit secrets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radar.agent import CAVEAT_ES, RadarAgent  # noqa: E402
from radar.llm import get_llm  # noqa: E402
from radar.search import PostgresBackend, RestBackend, SearchFilters  # noqa: E402
from radar.tools import CAVEAT_TEXT, PUBLIC_SUPABASE_KEY, PUBLIC_SUPABASE_URL, PropertySpec, Radar  # noqa: E402

st.set_page_config(page_title="BA Property Radar", page_icon="🏙️", layout="wide")

for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "GEMINI_MODEL", "GROQ_MODEL"):
    try:
        if k in st.secrets and not os.environ.get(k):
            os.environ[k] = st.secrets[k]
    except FileNotFoundError:  # no secrets file locally
        break

AREAS = {
    "Palermo": ["Palermo Hollywood", "Palermo Soho", "Palermo Chico", "Palermo Nuevo", "Palermo Viejo", "Las Cañitas", "Botánico", "Barrio Parque"],
    "Belgrano": ["Belgrano R", "Belgrano C", "Belgrano Chico", "Barrio Chino"],
    "Núñez": ["Lomas de Núñez"],
    "Saavedra": [],
}
SIGNAL_ES = {"strong": "🟢 Oportunidad fuerte", "possible": "🟡 Posible oportunidad", "market": "⚪ Precio de mercado",
             "overpriced": "🔴 Sobrevaluado", "special_sale": "⚫ Venta especial"}
CAVEAT_FROM_EN = {v: CAVEAT_ES.get(k, v) for k, v in CAVEAT_TEXT.items()}
EXAMPLES = [
    "Oportunidades en Núñez de más de 80 m2 apto crédito",
    "Depto luminoso con balcón en Palermo Hollywood hasta 200 mil, 3 ambientes",
    "Casa con jardín y parrilla en Saavedra entre 300k y 450k",
    "¿Cuánto vale un depto de 50 m2 en Belgrano R con cochera?",
    "Precio del m2 en Palermo para 2 ambientes",
]


# ------------------------------------------------------------------ resources
@st.cache_resource(show_spinner="Cargando el modelo de embeddings…")
def embedder():
    if os.environ.get("RADAR_EMBEDDER") == "hashing":  # local development against a test database
        from radar.embeddings import HashingEmbedder

        return HashingEmbedder()
    try:
        from radar.embeddings import FastEmbedEmbedder

        e = FastEmbedEmbedder()
        e.embed(["prueba"])
        return e
    except Exception:  # noqa: BLE001 - without it the search still works (keywords + filters)
        return None


@st.cache_resource(show_spinner="Entrenando el modelo de precios (solo la primera vez)…")
def radar() -> Radar:
    dsn = os.environ.get("RADAR_DB_URL")
    backend = PostgresBackend(dsn) if dsn else RestBackend(PUBLIC_SUPABASE_URL, PUBLIC_SUPABASE_KEY)
    r = Radar(backend, embedder())
    _ = r.model
    return r


def llm_for(choice: str):
    return get_llm({"Automático": "auto", "Gemini": "gemini", "Groq": "groq", "Sin LLM": "offline"}[choice])


# ------------------------------------------------------------------ ui helpers
def money(v) -> str:
    return f"USD {float(v):,.0f}".replace(",", ".") if v is not None else "n/d"


def listing_card(r: dict, key: str) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown(f"**{r['summary']}**  \n`{r['id']}`" + (f" · {r['address']}" if r.get("address") else ""))
        c2.markdown(f"### {money(r['price_usd'])}")
        sig = SIGNAL_ES.get(r.get("signal"), r.get("signal"))
        disc = r.get("discount_vs_expected")
        line = sig
        if disc is not None and r.get("expected_price_usd"):
            line += f" · esperado {money(r['expected_price_usd'])} ({abs(float(disc)):.0%} {'debajo' if float(disc) < 0 else 'arriba'})"
        if r.get("price_m2_usd"):
            line += f" · {money(r['price_m2_usd'])}/m²"
        st.caption(line)
        if r.get("caveats"):
            st.caption("⚠️ " + ", ".join(CAVEAT_FROM_EN.get(c, c) for c in r["caveats"]))
        if r.get("why"):
            with st.expander("¿Por qué esta señal?"):
                st.write(r["why"])


def results_map(results: list[dict], rows: list[dict]) -> None:
    pts = [{"lat": x["lat"], "lon": x["lng"], "color": "#16a34a" if x.get("signal") == "strong" else
            "#ca8a04" if x.get("signal") == "possible" else "#dc2626" if x.get("signal") == "overpriced" else "#64748b"}
           for x in rows if x.get("lat") and x.get("lng")]
    if pts:
        st.map(pd.DataFrame(pts), latitude="lat", longitude="lon", color="color", size=40, height=360)


# ------------------------------------------------------------------ page
st.title("🏙️ BA Property Radar")
st.markdown("Buscador de departamentos, PH y casas en venta en **Palermo, Belgrano, Núñez y Saavedra**, con un modelo que "
            "estima el precio esperado de cada aviso y marca oportunidades. Preguntale en lenguaje natural o usá los filtros.")
st.info("Los avisos son **sintéticos**: generados a partir de estadísticas agregadas de ~20.000 avisos reales, para poder "
        "publicar la demo sin exponer datos de terceros. Las señales son estimaciones de un modelo, no tasaciones.", icon="ℹ️")

tab_chat, tab_search, tab_market, tab_value, tab_about = st.tabs(
    ["💬 Preguntale al radar", "🔎 Buscador", "📈 Mercado", "🏷️ Tasador", "⚙️ Cómo funciona"])

with tab_chat:
    c1, c2 = st.columns([3, 1])
    provider = c2.radio("Modelo", ["Automático", "Gemini", "Groq", "Sin LLM"], help="Automático: Gemini, si falla Groq, "
                        "y si no hay ninguno, un parser propio + respuesta armada con plantilla.")
    def _pick():
        st.session_state["question"] = st.session_state.pop("example")

    c1.pills("Probá con un ejemplo", EXAMPLES, key="example", on_change=_pick)
    q = st.chat_input("Ej.: PH para reciclar en Belgrano hasta 180 mil")
    question = q or st.session_state.pop("question", None)
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("Pensando…"):
            try:
                llm = llm_for(provider)
            except Exception as exc:  # noqa: BLE001 - e.g. a provider picked without its key
                st.warning(f"No pude usar {provider}: {exc}. Sigo sin LLM.")
                llm = None
            res = RadarAgent(radar(), llm).ask(question)
            st.markdown(res.answer)
            out = next((s.output for s in res.steps if s.name == "tool"), {})
            cards = (out.get("results") or out.get("listings") or ([out] if out.get("id") else [])) if isinstance(out, dict) else []
            cited = [c for c in cards if c.get("id") in res.citations] or cards
            if cited:
                st.markdown("**Avisos citados**")
                for c in cited:
                    listing_card(c, key=f"chat-{c['id']}")
            st.caption(f"Plan: {'LLM' if res.planner == 'llm' else 'parser de reglas'} · respuesta: {res.answerer} · "
                       f"{len(res.citations)} citas verificadas" + (f" · {len(res.dropped_citations)} descartadas" if res.dropped_citations else "")
                       + f" · {sum(s.ms for s in res.steps) / 1000:.1f} s")
            with st.expander("Cómo lo resolvió (traza)"):
                st.json(res.to_dict()["plan"])
                st.dataframe(pd.DataFrame([{"paso": s.name, "ms": s.ms, **{k: str(v) for k, v in s.meta.items()}} for s in res.steps]),
                             hide_index=True)

with tab_search:
    with st.form("search"):
        text = st.text_input("Qué buscás (opcional)", placeholder="luminoso, silencioso, con vista…")
        c1, c2, c3, c4 = st.columns(4)
        hoods = c1.multiselect("Barrio", list(AREAS))
        subs = c2.multiselect("Sub-barrio", [s for h in (hoods or AREAS) for s in AREAS[h]])
        types = c3.multiselect("Tipo", ["Departamento", "PH", "Casa"])
        rooms = c4.select_slider("Ambientes", options=[1, 2, 3, 4, 5, 6], value=(1, 6))
        c5, c6, c7 = st.columns(3)
        price = c5.slider("Precio (miles de USD)", 30, 1500, (30, 1500), step=10)
        amen = c6.multiselect("Con", ["balcon", "terraza", "jardin", "pileta", "parrilla", "gimnasio", "sum", "baulera", "seguridad"])
        only_opp = c7.toggle("Solo oportunidades", value=True)
        credit = c7.toggle("Solo apto crédito")
        go = st.form_submit_button("Buscar", type="primary")
    if go:
        f = SearchFilters(
            neighborhoods=hoods or None, sub_neighborhoods=subs or None, property_types=types or None,
            min_rooms=rooms[0] if rooms[0] > 1 else None, max_rooms=rooms[1] if rooms[1] < 6 else None,
            min_price=price[0] * 1000 if price[0] > 30 else None, max_price=price[1] * 1000 if price[1] < 1500 else None,
            required_amenities=amen or None, signals=["strong", "possible"] if only_opp else None,
            exclude_caveats=["no_credit"] if credit else None,
        )
        with st.spinner("Buscando…"):
            res = radar().search_listings(text or None, f, limit=25, explain=True)
            raw = radar().backend.rpc("get_listings", {"ids": [r["id"] for r in res["results"]]}) if res["results"] else []
        st.write(f"{res['count']} resultados" + (" (máximo 25)" if res["count"] == 25 else ""))
        if not res["count"]:
            st.warning("Sin resultados: probá subir el precio o sumar barrios.")
        results_map(res["results"], raw)
        for r in res["results"]:
            listing_card(r, key=f"s-{r['id']}")

with tab_market:
    c1, c2, c3 = st.columns(3)
    hood = c1.selectbox("Barrio", ["Todos", *AREAS])
    ptype = c2.selectbox("Tipo", ["Todos", "Departamento", "PH", "Casa"])
    rms = c3.selectbox("Ambientes", ["Todos", 1, 2, 3, 4, 5])
    stats = radar().neighborhood_stats(None if hood == "Todos" else hood, None if ptype == "Todos" else ptype,
                                       None if rms == "Todos" else int(rms))
    if "error" in stats:
        st.warning("No hay suficientes avisos para esa combinación.")
    else:
        df = pd.DataFrame(stats["areas"]).sort_values("median_price_m2", ascending=False)
        st.bar_chart(df, x="area", y="median_price_m2", horizontal=True, y_label="", x_label="Mediana USD/m²", height=320)
        st.dataframe(df.rename(columns={"area": "Zona", "listings": "Avisos", "median_price_usd": "Precio mediano",
                                        "median_price_m2": "USD/m² (mediana)", "p25_price_m2": "USD/m² p25",
                                        "p75_price_m2": "USD/m² p75", "median_m2": "m² mediana",
                                        "median_expenses_ars": "Expensas (ARS)", "opportunities": "Oportunidades",
                                        "overpriced": "Sobrevaluados"}), hide_index=True)

with tab_value:
    with st.form("value"):
        c1, c2, c3 = st.columns(3)
        hood = c1.selectbox("Barrio", list(AREAS), key="v_hood")
        sub = c1.selectbox("Sub-barrio", ["(ninguno)", *AREAS[hood]], key="v_sub")
        ptype = c2.selectbox("Tipo", ["Departamento", "PH", "Casa"], key="v_type")
        covered = c2.number_input("m² cubiertos", 15, 1000, 55)
        uncovered = c2.number_input("m² descubiertos", 0, 1000, 0)
        rooms_v = c3.number_input("Ambientes", 1, 10, 2)
        age = c3.number_input("Antigüedad (años)", 0, 120, 20)
        parking = c3.checkbox("Cochera")
        ok = st.form_submit_button("Estimar precio", type="primary")
    if ok:
        est = radar().estimate_price(PropertySpec(
            neighborhood=hood, sub_neighborhood=None if sub == "(ninguno)" else sub, property_type=ptype,
            covered_m2=covered, uncovered_m2=uncovered, rooms=rooms_v, parking=parking, age_years=age))
        lo, hi = est["typical_range_usd"]
        c1, c2 = st.columns(2)
        c1.metric("Precio esperado", money(est["expected_price_usd"]))
        c2.metric("USD/m²", money(est["expected_price_m2_usd"]))
        st.caption(f"Rango típico: {money(lo)} a {money(hi)} · superficie homogeneizada {est['homogenized_m2']} m²")

with tab_about:
    st.markdown("""
**Qué hay atrás**

1. **Modelo de precios**: gradient boosting sobre USD/m² más comparables del mismo sub-barrio. Un aviso es
   *oportunidad fuerte* solo si el modelo **y** los comparables coinciden en que está barato. Error mediano 11,7% sobre datos reales.
2. **Búsqueda híbrida** en Postgres (Supabase): filtros duros + texto completo en español + similitud semántica
   (embeddings multilingües locales), fusionados con Reciprocal Rank Fusion.
3. **Agente**: el LLM convierte la pregunta en filtros validados con Pydantic, llama a las herramientas y responde
   citando avisos. Un control borra cualquier aviso que el LLM nombre sin haberlo recuperado. Si Gemini y Groq no
   responden, un parser propio sigue funcionando.
4. **Servidor MCP** con las mismas herramientas, para usar el radar desde Claude Desktop o Cursor.

Costo de operación: USD 0 (capas gratuitas de Supabase, Gemini, Groq, GitHub Actions y Streamlit).
""")
    st.caption(f"Embeddings semánticos: {'activos' if embedder() else 'no disponibles (búsqueda por palabras + filtros)'}")
