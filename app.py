# =====================================================================
# EVALUACIÓN FINAL · INC-2505 Análisis y Exploración de Datos
# Retención de socios de un gimnasio en Yecapixtla, Morelos
# Autor: Miguel Ángel Rodríguez Espino
# =====================================================================
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Retención de socios · Gimnasio", page_icon="🏋️", layout="wide")

# Paleta: gris para el contexto, un solo color fuerte para lo importante
GRIS = "#B8BEC6"
AZUL = "#17365D"
ROJO = "#C0392B"
COLORES_SEGMENTO = {
    "En riesgo de abandono": ROJO,
    "Nuevos en adaptación": "#E69F00",
    "Comprometidos constantes": "#2E86AB",
    "Socios premium": AZUL,
}
VARIABLES = ["visitas_mes", "minutos_sesion", "antiguedad_meses", "dias_sin_asistir", "gasto_extra_mxn"]
NOMBRES = {
    "visitas_mes": "Visitas al mes",
    "minutos_sesion": "Minutos por sesión",
    "antiguedad_meses": "Antigüedad (meses)",
    "dias_sin_asistir": "Días sin asistir",
    "gasto_extra_mxn": "Gasto extra (MXN/mes)",
}


def estilo(fig, alto=380):
    """Gráfica limpia: sin bordes, cuadrícula tenue y márgenes pequeños."""
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="white", font=dict(size=13),
                      title_font=dict(size=16, color=AZUL))
    fig.update_xaxes(showgrid=False, linecolor="#DDD")
    fig.update_yaxes(gridcolor="#EEE", linecolor="#DDD")
    return fig


# =====================================================================
# 1. DATOS (U1): simulación reproducible en DuckDB con problemas de calidad
# =====================================================================
SQL_SIMULACION = """
CREATE TABLE socios_limpios_origen AS
WITH base AS (
    SELECT
        i AS n,
        -- Perfil oculto: solo sirve para simular. NUNCA entra al análisis.
        CASE WHEN r < 0.30 THEN 'comprometido'
             WHEN r < 0.55 THEN 'riesgo'
             WHEN r < 0.80 THEN 'nuevo'
             ELSE 'premium' END AS perfil,
        random() AS a1, random() AS a2, random() AS a3,   -- visitas
        random() AS b1, random() AS b2, random() AS b3,   -- minutos
        random() AS c1, random() AS c2, random() AS c3,   -- antigüedad
        random() AS d1, random() AS d2, random() AS d3,   -- días sin asistir
        random() AS e1, random() AS e2, random() AS e3,   -- gasto extra
        random() AS u_plan, random() AS u_hora, random() AS u_coach
    FROM (SELECT i, random() AS r FROM generate_series(1, 320) t(i))
),
z AS (  -- suma de 3 uniformes: aproximación a una normal (media 0, desv. ~1)
    SELECT *,
        (a1 + a2 + a3 - 1.5) * 2 AS z_vis,
        (b1 + b2 + b3 - 1.5) * 2 AS z_min,
        (c1 + c2 + c3 - 1.5) * 2 AS z_ant,
        (d1 + d2 + d3 - 1.5) * 2 AS z_dias,
        (e1 + e2 + e3 - 1.5) * 2 AS z_gasto,
        CASE WHEN perfil = 'premium' THEN u_coach < 0.70 ELSE u_coach < 0.20 END AS tiene_coach
    FROM base
)
SELECT
    printf('S-%04d', n) AS socio_id,
    CASE perfil
        WHEN 'comprometido' THEN CASE WHEN u_plan < 0.6 THEN 'Anual' WHEN u_plan < 0.9 THEN 'Trimestral' ELSE 'Mensual' END
        WHEN 'premium'      THEN CASE WHEN u_plan < 0.7 THEN 'Anual' ELSE 'Trimestral' END
        ELSE                     CASE WHEN u_plan < 0.7 THEN 'Mensual' ELSE 'Trimestral' END
    END AS plan,
    CASE WHEN u_hora < 0.30 THEN 'Mañana' WHEN u_hora < 0.70 THEN 'Tarde' ELSE 'Noche' END AS horario,
    CASE WHEN tiene_coach THEN 'Sí' ELSE 'No' END AS entrenador_personal,
    ROUND(GREATEST(0, LEAST(30,
        CASE perfil WHEN 'comprometido' THEN 17 + 3.0 * z_vis
                    WHEN 'riesgo'       THEN 3.5 + 1.6 * z_vis
                    WHEN 'nuevo'        THEN 10 + 2.5 * z_vis
                    ELSE                     15 + 3.0 * z_vis END
        + CASE WHEN tiene_coach THEN 2.0 ELSE 0 END)), 0) AS visitas_mes,
    ROUND(GREATEST(20,
        CASE perfil WHEN 'comprometido' THEN 75 + 10 * z_min
                    WHEN 'riesgo'       THEN 45 + 10 * z_min
                    WHEN 'nuevo'        THEN 55 + 10 * z_min
                    ELSE                     92 + 10 * z_min END), 0) AS minutos_sesion,
    ROUND(GREATEST(1,
        CASE perfil WHEN 'comprometido' THEN 26 + 6 * z_ant
                    WHEN 'riesgo'       THEN 14 + 5 * z_ant
                    WHEN 'nuevo'        THEN 2.5 + 1 * z_ant
                    ELSE                     22 + 6 * z_ant END), 0) AS antiguedad_meses,
    ROUND(GREATEST(0,
        CASE perfil WHEN 'comprometido' THEN 3 + 1.2 * z_dias
                    WHEN 'riesgo'       THEN 24 + 5 * z_dias
                    WHEN 'nuevo'        THEN 6 + 2 * z_dias
                    ELSE                     3 + 1.2 * z_dias END), 0) AS dias_sin_asistir,
    ROUND(GREATEST(0,
        CASE perfil WHEN 'comprometido' THEN 180 + 50 * z_gasto
                    WHEN 'riesgo'       THEN 60 + 25 * z_gasto
                    WHEN 'nuevo'        THEN 120 + 35 * z_gasto
                    ELSE                     620 + 80 * z_gasto END), 2) AS gasto_extra_mxn
FROM z;

-- Problemas de calidad DISEÑADOS A PROPÓSITO (como en un sistema real de check-in):
--  * ~6 % de minutos y gasto sin capturar (NULL)
--  * ~3 % de sesiones con salida no registrada (minutos absurdos: 300 a 900)
--  * ~2 % de visitas duplicadas por doble lectura del torniquete (más de 31 al mes)
--  * 6 registros duplicados por una doble importación
CREATE TABLE socios_raw AS
SELECT
    socio_id, plan, horario, entrenador_personal,
    CASE WHEN random() < 0.02 THEN visitas_mes * 3 + 20 ELSE visitas_mes END AS visitas_mes,
    CASE WHEN random() < 0.06 THEN NULL
         WHEN random() < 0.03 THEN ROUND(300 + random() * 600, 0)
         ELSE minutos_sesion END AS minutos_sesion,
    antiguedad_meses,
    dias_sin_asistir,
    CASE WHEN random() < 0.06 THEN NULL ELSE gasto_extra_mxn END AS gasto_extra_mxn
FROM socios_limpios_origen;

INSERT INTO socios_raw
SELECT * FROM socios_raw USING SAMPLE 6 ROWS;
"""


@st.cache_data
def cargar_datos():
    con = duckdb.connect(database=":memory:")
    con.execute("SELECT setseed(0.42);")
    con.execute(SQL_SIMULACION)
    crudo = con.execute("SELECT * FROM socios_raw ORDER BY socio_id").df()
    con.close()
    return crudo


# =====================================================================
# 2. LIMPIEZA (U3): duplicados -> errores a nulos -> mediana -> capping -> escalado
# =====================================================================
def limites_tukey(serie, k=1.5):
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


@st.cache_data
def limpiar(crudo):
    df = crudo.copy()
    bitacora = []

    # a) Duplicados por doble importación
    antes = len(df)
    df = df.drop_duplicates(subset="socio_id").reset_index(drop=True)
    bitacora.append(("Duplicados eliminados", antes - len(df)))

    # b) Sesiones sin salida registrada (300 a 900 min): no es un dato real, es un
    #    error del torniquete. Se marcan como faltantes para imputarlas en el paso c.
    li_min, ls_min = limites_tukey(df["minutos_sesion"].dropna())
    errores_min = int((df["minutos_sesion"] > ls_min).sum())
    df.loc[df["minutos_sesion"] > ls_min, "minutos_sesion"] = np.nan
    bitacora.append((f"Sesiones sin salida registrada (> {ls_min:.0f} min) marcadas como faltantes", errores_min))

    # c) Imputación por MEDIANA (robusta: no la arrastran los valores extremos)
    for col in ["minutos_sesion", "gasto_extra_mxn"]:
        nulos = int(df[col].isna().sum())
        mediana = df[col].median()
        df[col] = df[col].fillna(mediana)
        bitacora.append((f"Faltantes imputados con la mediana en {col} (mediana = {mediana:.1f})", nulos))

    # d) Capping / winsorización con las vallas de Tukey: dobles lecturas del torniquete
    li, ls = limites_tukey(df["visitas_mes"])
    li = max(li, 0)
    fuera = int(((df["visitas_mes"] < li) | (df["visitas_mes"] > ls)).sum())
    df["visitas_mes"] = df["visitas_mes"].clip(li, ls)
    limites = {"visitas_mes": (li, ls), "minutos_sesion": (li_min, ls_min)}
    bitacora.append((f"Visitas recortadas (capping) al rango [{li:.1f}, {ls:.1f}]", fuera))
    # El gasto NO se recorta: Tukey marca a los socios premium, pero son clientes reales.

    # e) Escalado min-max (0 a 1) para un índice de compromiso legible
    def minmax(s):
        return (s - s.min()) / (s.max() - s.min())
    df["indice_compromiso"] = (100 * (
        0.35 * minmax(df["visitas_mes"])
        + 0.20 * minmax(df["minutos_sesion"])
        + 0.15 * minmax(df["antiguedad_meses"])
        + 0.30 * (1 - minmax(df["dias_sin_asistir"]))
    )).round(1)

    return df, bitacora, limites


@st.cache_data
def segmentar(df, k_forzado=None):
    """K-means (U5) sobre variables estandarizadas con z-score."""
    X = StandardScaler().fit_transform(df[VARIABLES])
    siluetas = {}
    for k in range(2, 9):
        etiquetas = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
        siluetas[k] = silhouette_score(X, etiquetas)
    k_optimo = max(siluetas, key=siluetas.get)
    k = k_forzado or k_optimo
    etiquetas = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
    return etiquetas, siluetas, k_optimo, k


def nombrar_segmentos(df, col="cluster"):
    """Nombra cada grupo según su centroide en unidades reales."""
    centros = df.groupby(col)[VARIABLES].mean()
    pendientes = list(centros.index)
    nombres = {}
    reglas = [
        ("En riesgo de abandono", "dias_sin_asistir", "max"),
        ("Socios premium", "gasto_extra_mxn", "max"),
        ("Nuevos en adaptación", "antiguedad_meses", "min"),
        ("Comprometidos constantes", "visitas_mes", "max"),
    ]
    for nombre, var, criterio in reglas:
        if not pendientes:
            break
        sub = centros.loc[pendientes, var]
        elegido = sub.idxmax() if criterio == "max" else sub.idxmin()
        nombres[elegido] = nombre
        pendientes.remove(elegido)
    for i, c in enumerate(pendientes, start=1):
        nombres[c] = f"Segmento adicional {i}"
    return nombres


ACCIONES = {
    "En riesgo de abandono": "Llamada o WhatsApp al día 10 sin asistir + una semana gratis de clases grupales para reactivarlos.",
    "Nuevos en adaptación": "Programa de bienvenida de 4 semanas: rutina guiada y una sesión de seguimiento con coach al mes.",
    "Comprometidos constantes": "Programa de referidos (un mes gratis por amigo inscrito) y oferta para pasar a plan anual.",
    "Socios premium": "Membresía VIP: acceso preferente a entrenadores y descuento en la tienda para retener su gasto.",
}

# =====================================================================
# CARGA Y FILTROS (elemento interactivo)
# =====================================================================
crudo = cargar_datos()
limpio, bitacora, limites = limpiar(crudo)

st.sidebar.header("🔎 Filtros")
planes = st.sidebar.multiselect("Tipo de plan", ["Mensual", "Trimestral", "Anual"],
                                default=["Mensual", "Trimestral", "Anual"])
horarios = st.sidebar.multiselect("Horario preferido", ["Mañana", "Tarde", "Noche"],
                                  default=["Mañana", "Tarde", "Noche"])
st.sidebar.caption("Los filtros cambian todas las pestañas excepto la de limpieza.")

etiquetas, siluetas, k_optimo, _ = segmentar(limpio)
st.sidebar.divider()
k_usuario = st.sidebar.slider("Número de segmentos (k) para explorar", 2, 8, k_optimo,
                              help=f"La silueta recomienda k = {k_optimo}")
etiquetas, _, _, k_actual = segmentar(limpio, k_usuario)
limpio = limpio.assign(cluster=etiquetas)
mapa = nombrar_segmentos(limpio)
limpio["segmento"] = limpio["cluster"].map(mapa)

df = limpio[limpio["plan"].isin(planes) & limpio["horario"].isin(horarios)]
if len(df) < 20:
    st.warning("Con estos filtros quedan menos de 20 socios. Amplía los filtros.")
    st.stop()

# =====================================================================
# ENCABEZADO Y KPI
# =====================================================================
pct_riesgo = 100 * (df["segmento"] == "En riesgo de abandono").mean()
st.title("🏋️ ¿Cómo retener a más socios del gimnasio?")
st.markdown(
    f"**{pct_riesgo:.0f} % de los socios está en riesgo de abandono.** "
    "Este tablero muestra quiénes son, qué los diferencia y qué acción conviene para cada perfil."
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Socios analizados", f"{len(df)}")
k2.metric("En riesgo de abandono", f"{pct_riesgo:.0f} %")
k3.metric("Visitas promedio al mes", f"{df['visitas_mes'].mean():.1f}")
k4.metric("Gasto extra promedio", f"${df['gasto_extra_mxn'].mean():,.0f} MXN")

tabs = st.tabs(["1 · Situación", "2 · Exploración", "3 · Limpieza", "4 · Inferencia",
                "5 · Segmentos", "6 · Recomendación"])

# =====================================================================
# TAB 1 · SITUACIÓN Y DATOS (U1)
# =====================================================================
with tabs[0]:
    st.subheader("La situación")
    st.markdown("""
Un gimnasio de Yecapixtla, Morelos, pierde socios cada mes, pero no sabe **quiénes están por irse**
ni **qué hacer con cada tipo de socio**. Todos reciben las mismas promociones.

**Pregunta de decisión:** *¿Qué perfiles de socios existen y qué acción de retención conviene aplicar a cada uno?*
""")
    st.subheader("El dataset")
    st.markdown("""
Registros de **320 socios** de un mes, simulados en DuckDB con semilla fija (`setseed(0.42)`)
a partir de lo que guardaría el sistema de check-in y la caja del gimnasio.
""")
    st.dataframe(pd.DataFrame({
        "Variable": ["socio_id", "plan", "horario", "entrenador_personal", "visitas_mes",
                     "minutos_sesion", "antiguedad_meses", "dias_sin_asistir", "gasto_extra_mxn"],
        "Tipo": ["Identificador (seudónimo)", "Categórica nominal", "Categórica nominal",
                 "Categórica binaria", "Numérica discreta", "Numérica continua",
                 "Numérica discreta", "Numérica discreta", "Numérica continua"],
        "Fuente": ["Sistema de socios", "Contrato", "Check-in", "Contrato", "Torniquete",
                   "Torniquete (entrada/salida)", "Contrato", "Torniquete", "Caja (tienda y clases)"],
    }), hide_index=True, width="stretch")
    st.subheader("Ética y privacidad")
    st.markdown("""
- **Riesgo identificado:** los hábitos de asistencia revelan rutinas y horarios de personas reales.
- **Minimización:** no se usan nombres, teléfonos, edad ni datos de salud; solo un **seudónimo** (`S-0001`).
- **Uso permitido:** los segmentos sirven para ofrecer apoyo y beneficios, **nunca para subir precios** a nadie.
- **Protocolo:** en datos reales se pediría consentimiento mediante el aviso de privacidad
  (Ley Federal de Protección de Datos Personales en Posesión de los Particulares) y solo el gerente tendría acceso.
- **¿Por qué este dataset sirve?** Asistencia, permanencia y gasto son justo las señales que anticipan un abandono.
""")

# =====================================================================
# TAB 2 · ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA (U2)
# =====================================================================
with tabs[1]:
    var = st.selectbox("Variable a explorar", VARIABLES, format_func=NOMBRES.get)
    s = df[var]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Media", f"{s.mean():.1f}")
    c2.metric("Mediana", f"{s.median():.1f}")
    c3.metric("Desviación estándar", f"{s.std():.1f}")
    c4.metric("Rango", f"{s.min():.0f} – {s.max():.0f}")

    sesgo = "a la derecha (la media es mayor que la mediana)" if s.mean() > s.median() else "a la izquierda o simétrica"
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x=var, nbins=30, color_discrete_sequence=[AZUL],
                           title=f"La distribución de {NOMBRES[var].lower()} está sesgada {sesgo.split(' (')[0]}")
        fig.add_vline(s.mean(), line_dash="dash", line_color=ROJO, annotation_text="media")
        fig.add_vline(s.median(), line_dash="dot", line_color=GRIS, annotation_text="mediana")
        st.plotly_chart(estilo(fig), width="stretch")
    with col2:
        fig = px.box(df, x="plan", y=var, color_discrete_sequence=[AZUL],
                     category_orders={"plan": ["Mensual", "Trimestral", "Anual"]},
                     title=f"{NOMBRES[var]} por tipo de plan")
        st.plotly_chart(estilo(fig), width="stretch")

    li, ls = limites_tukey(s)
    atipicos = df[(s < li) | (s > ls)]
    st.markdown(f"**Regla de Tukey (IQR):** valores fuera de [{li:.1f}, {ls:.1f}] → **{len(atipicos)} socios atípicos**.")
    if var == "gasto_extra_mxn" and len(atipicos):
        st.info("Tukey marca como atípicos a los que más gastan, pero **no son errores**: son socios premium "
                "con entrenador y compras en tienda. Por eso el gasto no se recorta en la limpieza.")
    elif var == "dias_sin_asistir" and len(atipicos):
        st.info("Los socios con muchos días sin asistir no son un error de captura: "
                "**son la señal de abandono** que este proyecto quiere detectar.")

    medianas_plan = df.groupby("plan")[var].median().reindex(["Mensual", "Trimestral", "Anual"])
    st.markdown("**Comparación entre subgrupos (mediana por plan):** "
                + " · ".join(f"{p}: {v:.1f}" for p, v in medianas_plan.items()))
    if (var in ("dias_sin_asistir", "visitas_mes") and medianas_plan.notna().all()
            and df.groupby("plan")["visitas_mes"].median().idxmin() == "Mensual"):
        st.success("👉 **Conclusión accionable:** los socios con **plan mensual** son los que menos asisten "
                   "y más días pasan sin venir. Ahí debe empezar la campaña de retención.")

# =====================================================================
# TAB 3 · PREPARACIÓN Y LIMPIEZA (U3)
# =====================================================================
with tabs[2]:
    st.subheader("Qué problemas tenían los datos y cómo se resolvieron")
    st.dataframe(pd.DataFrame(bitacora, columns=["Paso", "Registros afectados"]),
                 hide_index=True, width="stretch")
    st.markdown("""
| Técnica | Por qué esta y no otra |
|---|---|
| **Imputación por mediana** | Faltaban minutos y gasto en ~6 % de los socios, y las sesiones de 300–900 min (salida sin registrar) tampoco son datos reales. La **media** se dispara con esos errores; la mediana no. Borrar esas filas habría perdido ~15 % de los socios. |
| **Capping (winsorización) con vallas de Tukey** | Las visitas de más de 30 al mes son dobles lecturas del torniquete. Se **recortan** al límite superior en lugar de borrar al socio, porque el resto de su registro es válido. |
| **Z-score** | K-means mide distancias: sin escalar, el gasto (cientos de pesos) dominaría a las visitas (decenas). |
| **Min-max** | Para crear un **índice de compromiso de 0 a 100** fácil de explicar al gerente. |
""")
    var_l = st.radio("Variable", ["minutos_sesion", "visitas_mes", "gasto_extra_mxn"],
                     format_func=NOMBRES.get, horizontal=True)
    crudo_sin_dup = crudo.drop_duplicates(subset="socio_id")
    comp = pd.concat([
        pd.DataFrame({"valor": crudo_sin_dup[var_l], "etapa": "Antes"}),
        pd.DataFrame({"valor": limpio[var_l], "etapa": "Después"}),
    ])
    a, d = crudo_sin_dup[var_l], limpio[var_l]
    fig = px.box(comp, x="etapa", y="valor", color="etapa",
                 color_discrete_map={"Antes": GRIS, "Después": AZUL},
                 title=f"La limpieza bajó la media de {NOMBRES[var_l].lower()} de {a.mean():.1f} a {d.mean():.1f}")
    fig.update_layout(showlegend=False)
    st.plotly_chart(estilo(fig, 420), width="stretch")
    st.dataframe(pd.DataFrame({
        "Medida": ["Nulos", "Media", "Mediana", "Desv. estándar", "Máximo"],
        "Antes": [int(a.isna().sum()), round(a.mean(), 1), round(a.median(), 1), round(a.std(), 1), round(a.max(), 1)],
        "Después": [int(d.isna().sum()), round(d.mean(), 1), round(d.median(), 1), round(d.std(), 1), round(d.max(), 1)],
    }), hide_index=True)

    # Cómo cambia un resultado: correlación visitas-gasto antes y después
    par = crudo_sin_dup[["visitas_mes", "gasto_extra_mxn"]].dropna()
    r_antes = stats.pearsonr(par["visitas_mes"], par["gasto_extra_mxn"])[0]
    r_despues = stats.pearsonr(limpio["visitas_mes"], limpio["gasto_extra_mxn"])[0]
    st.success(f"👉 **La limpieza cambia el resultado:** la correlación entre visitas y gasto pasa de "
               f"r = {r_antes:.2f} (datos sucios) a r = {r_despues:.2f} (datos limpios). "
               "Con los datos sin limpiar se habría subestimado la relación.")

# =====================================================================
# TAB 4 · ANÁLISIS INFERENCIAL (U4)
# =====================================================================
with tabs[3]:
    st.subheader("¿Los socios con entrenador personal asisten más?")
    con_coach = df.loc[df["entrenador_personal"] == "Sí", "visitas_mes"]
    sin_coach = df.loc[df["entrenador_personal"] == "No", "visitas_mes"]
    if len(con_coach) >= 3 and len(sin_coach) >= 3:
        st.latex(r"H_0: \mu_{con} = \mu_{sin} \qquad H_1: \mu_{con} > \mu_{sin}")
        lev_p = stats.levene(con_coach, sin_coach).pvalue
        iguales = lev_p > 0.05
        t, p = stats.ttest_ind(con_coach, sin_coach, equal_var=iguales, alternative="greater")
        dif = con_coach.mean() - sin_coach.mean()
        n1, n2 = len(con_coach), len(sin_coach)
        v1, v2 = con_coach.var(), sin_coach.var()
        if iguales:
            gl = n1 + n2 - 2
            ee = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / gl * (1 / n1 + 1 / n2))
        else:  # Welch
            ee = np.sqrt(v1 / n1 + v2 / n2)
            gl = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        tc = stats.t.ppf(0.975, gl)
        c1, c2, c3 = st.columns(3)
        c1.metric("Diferencia de medias", f"{dif:+.1f} visitas/mes")
        c2.metric("IC 95 %", f"[{dif - tc * ee:.1f}, {dif + tc * ee:.1f}]")
        c3.metric("Valor p", f"{p:.2e}")
        fig = px.box(df, x="entrenador_personal", y="visitas_mes", color="entrenador_personal",
                     color_discrete_map={"Sí": AZUL, "No": GRIS}, points="all",
                     title=f"Con entrenador personal se asiste {dif:.1f} veces más al mes")
        fig.update_layout(showlegend=False, xaxis_title="Entrenador personal", yaxis_title="Visitas al mes")
        st.plotly_chart(estilo(fig), width="stretch")
        decision = "Se **rechaza H₀**" if p < 0.05 else "**No se rechaza H₀**"
        st.markdown(f"""
- **Supuestos:** prueba de Levene p = {lev_p:.3f} → se usa la prueba t {'de Student (varianzas iguales)' if iguales else 'de Welch (varianzas distintas)'}.
  Con más de 30 socios por grupo, el teorema central del límite respalda la normalidad de las medias.
- **Decisión:** p = {p:.2e} {'<' if p < 0.05 else '≥'} 0.05 → {decision}.
- **Interpretación:** con 95 % de confianza, tener entrenador se asocia con entre {dif - tc * ee:.1f} y {dif + tc * ee:.1f} visitas más al mes.
""")
    else:
        st.info("Con estos filtros no hay socios suficientes en ambos grupos.")

    st.subheader("¿Quién viene más, gasta más?")
    reg = stats.linregress(df["visitas_mes"], df["gasto_extra_mxn"])
    fig = px.scatter(df, x="visitas_mes", y="gasto_extra_mxn", opacity=0.6,
                     color_discrete_sequence=[GRIS],
                     title=f"Cada visita extra al mes se asocia con ${reg.slope:.0f} MXN más de gasto (r = {reg.rvalue:.2f})")
    xs = np.linspace(df["visitas_mes"].min(), df["visitas_mes"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=reg.intercept + reg.slope * xs, mode="lines",
                             line=dict(color=ROJO, width=3), name="Recta de regresión"))
    fig.update_layout(xaxis_title="Visitas al mes", yaxis_title="Gasto extra (MXN)", showlegend=False)
    st.plotly_chart(estilo(fig), width="stretch")
    residuos = df["gasto_extra_mxn"] - (reg.intercept + reg.slope * df["visitas_mes"])
    p_norm = stats.shapiro(residuos).pvalue
    st.markdown(f"""
- **Modelo:** Gasto = {reg.intercept:.1f} + {reg.slope:.1f} × Visitas · R² = {reg.rvalue ** 2:.2f} · p = {reg.pvalue:.2e}
- **Pearson r = {reg.rvalue:.2f}:** relación positiva {'fuerte' if abs(reg.rvalue) > 0.7 else 'moderada' if abs(reg.rvalue) > 0.4 else 'débil'}.
- **Supuestos:** Shapiro-Wilk de los residuos p = {p_norm:.3f}
  ({'normales' if p_norm > 0.05 else 'no normales: el gasto mezcla grupos muy distintos (premium y no premium)'}).
- ⚠️ **Limitaciones:** correlación **no implica causalidad**. Venir más no *provoca* gastar más; los socios premium
  hacen ambas cosas. Los datos son simulados y de un solo mes.
""")

# =====================================================================
# TAB 5 · SEGMENTACIÓN K-MEANS (U5)
# =====================================================================
with tabs[4]:
    st.subheader(f"Se encontraron {k_optimo} perfiles de socios (silueta máxima)")
    sil = pd.DataFrame({"k": list(siluetas), "silueta": list(siluetas.values())})
    fig = px.line(sil, x="k", y="silueta", markers=True, color_discrete_sequence=[GRIS],
                  title=f"k = {k_optimo} logra la mejor silueta ({siluetas[k_optimo]:.3f})")
    fig.add_trace(go.Scatter(x=[k_optimo], y=[siluetas[k_optimo]], mode="markers",
                             marker=dict(size=16, color=ROJO), showlegend=False))
    st.plotly_chart(estilo(fig, 320), width="stretch")
    st.markdown(f"""
La **silueta** compara qué tan cerca está cada socio de su propio grupo contra el grupo vecino
(de −1 a 1). Se probaron k = 2 a 8 con las 5 variables estandarizadas (z-score) y se eligió **k = {k_optimo}**.
{'⚠️ Estás viendo k = ' + str(k_actual) + ' desde la barra lateral; la recomendación sigue siendo k = ' + str(k_optimo) + '.' if k_actual != k_optimo else ''}
""")
    col1, col2 = st.columns([3, 2])
    with col1:
        fig = px.scatter(df, x="visitas_mes", y="dias_sin_asistir", color="segmento",
                         color_discrete_map=COLORES_SEGMENTO, opacity=0.75,
                         hover_data=["socio_id", "plan", "gasto_extra_mxn"],
                         title="En riesgo: vienen poco y llevan semanas sin venir")
        centros = df.groupby("segmento")[["visitas_mes", "dias_sin_asistir"]].mean().reset_index()
        fig.add_trace(go.Scatter(x=centros["visitas_mes"], y=centros["dias_sin_asistir"], mode="markers",
                                 marker=dict(symbol="x", size=18, color="black"), name="Centroide"))
        fig.update_layout(xaxis_title="Visitas al mes", yaxis_title="Días sin asistir", legend_title="",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(estilo(fig, 450), width="stretch")
    with col2:
        conteo = df["segmento"].value_counts().reset_index()
        fig = px.bar(conteo, x="count", y="segmento", orientation="h", color="segmento",
                     color_discrete_map=COLORES_SEGMENTO, text="count", title="Socios por segmento")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="")
        st.plotly_chart(estilo(fig, 450), width="stretch")

    perfil = df.groupby("segmento").agg(
        socios=("socio_id", "count"),
        visitas_mes=("visitas_mes", "mean"),
        minutos_sesion=("minutos_sesion", "mean"),
        antiguedad_meses=("antiguedad_meses", "mean"),
        dias_sin_asistir=("dias_sin_asistir", "mean"),
        gasto_extra_mxn=("gasto_extra_mxn", "mean"),
        indice_compromiso=("indice_compromiso", "mean"),
    ).round(1)
    perfil["acción"] = perfil.index.map(lambda s: ACCIONES.get(s, "Revisar manualmente"))
    st.markdown("**Perfil promedio de cada segmento (unidades reales)**")
    st.dataframe(perfil, width="stretch")

# =====================================================================
# TAB 6 · RECOMENDACIÓN (storytelling)
# =====================================================================
with tabs[5]:
    riesgo = limpio[limpio["segmento"] == "En riesgo de abandono"]
    premium = limpio[limpio["segmento"] == "Socios premium"]
    st.subheader("Lo que sabemos")
    st.markdown(f"""
1. **{len(riesgo)} socios ({100 * len(riesgo) / len(limpio):.0f} %) están en riesgo de abandono:**
   vienen {riesgo['visitas_mes'].mean():.0f} veces al mes y llevan {riesgo['dias_sin_asistir'].mean():.0f} días sin asistir.
   El {100 * (riesgo['plan'] == 'Mensual').mean():.0f} % tiene **plan mensual**, el más fácil de cancelar.
2. **Tener entrenador personal se asocia con más asistencia**, y quien asiste más también gasta más en el gimnasio.
3. **Los socios premium ({len(premium)}) generan {100 * premium['gasto_extra_mxn'].sum() / limpio['gasto_extra_mxn'].sum():.0f} %
   del gasto extra** aunque son solo el {100 * len(premium) / len(limpio):.0f} % de los socios.
""")
    st.subheader("Lo que aún no sabemos")
    st.markdown("""
- Si el entrenador **causa** la mayor asistencia o si los socios más motivados son los que lo contratan.
- Si estos perfiles se mantienen en otros meses (los datos son de un solo mes y simulados).
""")
    st.subheader("✅ Recomendación")
    st.markdown("""
**Lanzar un piloto de retención de 8 semanas con una acción distinta por segmento**,
empezando por los socios en riesgo, y medir si baja la tasa de cancelación.
""")
    for seg, accion in ACCIONES.items():
        n = int((limpio["segmento"] == seg).sum())
        if n:
            st.markdown(f"- **{seg}** ({n} socios): {accion}")
    st.markdown("""
**Para saber si el entrenador causa la asistencia:** ofrecer una sesión gratuita con coach a la mitad
(al azar) de los socios en riesgo y comparar su asistencia contra la otra mitad durante el piloto.
""")

st.divider()
st.caption("Datos sintéticos generados en DuckDB (setseed 0.42) · INC-2505 Análisis y Exploración de Datos · "
           "Miguel Ángel Rodríguez Espino · TecNM Campus Cuautla")
