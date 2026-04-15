import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# Configuración de la página
st.set_page_config(page_title="Recomendador de Géneros Musicales", layout="wide")
st.title("🎵 Sistema de Recomendación de Géneros Musicales")
st.markdown("""
Este sistema utiliza **filtrado colaborativo basado en usuarios**.  
Dados los gustos musicales de otros usuarios (calificaciones de 0 a 5),  
recomienda un nuevo género a un usuario objetivo.
""")

# ============================================================
# 1. CARGA DE DATOS (con caché)
# ============================================================
@st.cache_data
def cargar_datos(ruta_respuestas="responses.csv", ruta_columnas="columns.csv"):
    """Carga y filtra las columnas de géneros musicales."""
    try:
        df_resp = pd.read_csv(ruta_respuestas, encoding='latin-1')
        df_cols = pd.read_csv(ruta_columnas, encoding='latin-1')
    except FileNotFoundError as e:
        st.error(f"No se encontró el archivo: {e.filename}. Asegúrate de que esté en el mismo directorio.")
        return None, None

    # Lista de géneros según el diccionario original
    generos_musica = [
        "Dance", "Folk", "Country", "Classical music", "Musical", "Pop",
        "Rock", "Metal or Hardrock", "Punk", "Hiphop, Rap", "Reggae, Ska",
        "Swing, Jazz", "Rock n roll", "Alternative", "Latino", "Techno, Trance",
        "Opera"
    ]
    
    columnas_orig = []
    generos_clean = []
    for gen in generos_musica:
        fila = df_cols[df_cols['short'] == gen]
        if not fila.empty:
            col_orig = fila['original'].values[0]
            if col_orig in df_resp.columns:
                columnas_orig.append(col_orig)
                generos_clean.append(gen)
    
    matriz = df_resp[columnas_orig].fillna(0)
    matriz = matriz.apply(pd.to_numeric, errors='coerce').fillna(0)
    
    usuarios = [f'Usuario_{i}' for i in range(matriz.shape[0])]
    df_usuarios = pd.DataFrame(matriz.values, index=usuarios, columns=generos_clean)
    return df_usuarios, generos_clean

# Cargar datos
df_usuarios, generos = cargar_datos()
if df_usuarios is None:
    st.stop()

st.success(f"Datos cargados correctamente: {df_usuarios.shape[0]} usuarios y {df_usuarios.shape[1]} géneros.")

# Mostrar vista previa de la matriz
with st.expander("📊 Ver matriz usuario‑género (primeros 10 usuarios)"):
    st.dataframe(df_usuarios.head(10), use_container_width=True)
    
    # Mapa de calor de la matriz completa (opcional, puede ser pesado)
    if st.checkbox("Mostrar mapa de calor de toda la matriz"):
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(df_usuarios, cmap="viridis", cbar_kws={'label': 'Calificación'}, ax=ax)
        ax.set_title("Matriz de Calificaciones: Usuarios vs Géneros")
        st.pyplot(fig)

# ============================================================
# 2. SELECCIÓN DEL USUARIO OBJETIVO Y PARÁMETROS
# ============================================================
st.sidebar.header("🎯 Configuración del Usuario Objetivo")
opcion_usuario = st.sidebar.radio("¿Cómo definir el perfil?", ("Seleccionar usuario existente", "Ingresar calificaciones manualmente"))

perfil_modificado = None
indices_ocultos = []
generos_conocidos = []

if opcion_usuario == "Seleccionar usuario existente":
    usuario_objetivo = st.sidebar.selectbox("Elige un usuario", df_usuarios.index)
    perfil_original = df_usuarios.loc[usuario_objetivo].values.copy()
    
    st.sidebar.markdown("---")
    ocultar_automatico = st.sidebar.checkbox("Ocultar algunos géneros (simular nuevo usuario)", value=True)
    
    if ocultar_automatico:
        num_ocultar = st.sidebar.slider("Número de géneros a ocultar", 1, len(generos), 5)
        np.random.seed(42)  # reproducible
        indices_ocultos = np.random.choice(len(generos), size=num_ocultar, replace=False)
        perfil_modificado = perfil_original.copy()
        perfil_modificado[indices_ocultos] = 0
        generos_conocidos = [generos[i] for i in range(len(generos)) if i not in indices_ocultos]
    else:
        perfil_modificado = perfil_original.copy()
        generos_conocidos = generos
        st.sidebar.info("No se oculta ningún género. El sistema recomendará entre todos los géneros (puede recomendar uno ya calificado).")
    
else:
    # Entrada manual de calificaciones
    st.sidebar.markdown("**Introduce tus calificaciones (0 = no conozco / no me gusta, 5 = me encanta)**")
    perfil_modificado = []
    for gen in generos:
        val = st.sidebar.slider(gen, 0, 5, 0, key=f"slider_{gen}")
        perfil_modificado.append(val)
    perfil_modificado = np.array(perfil_modificado)
    generos_conocidos = [generos[i] for i, v in enumerate(perfil_modificado) if v > 0]
    indices_ocultos = [i for i, v in enumerate(perfil_modificado) if v == 0]
    st.sidebar.caption("Los géneros con calificación 0 serán candidatos para recomendación.")

k = st.sidebar.slider("Número de vecinos (k)", 1, min(20, len(df_usuarios)), 3)
recomendar = st.sidebar.button("🔍 Recomendar género")

# ============================================================
# 3. MOSTRAR PERFIL DEL USUARIO OBJETIVO
# ============================================================
col1, col2 = st.columns(2)
with col1:
    st.subheader("📝 Perfil del usuario objetivo")
    if opcion_usuario == "Seleccionar usuario existente" and "usuario_objetivo" in locals():
        st.write(f"**Usuario base:** {usuario_objetivo}")
    st.write("**Calificaciones conocidas (valores > 0):**")
    for gen, val in zip(generos, perfil_modificado):
        if val > 0:
            st.write(f"- {gen}: {val}")
    st.write("**Géneros no calificados (a recomendar):**")
    for i, gen in enumerate(generos):
        if perfil_modificado[i] == 0:
            st.write(f"- {gen}")

with col2:
    if len(generos_conocidos) > 0:
        # Gráfico de barras del perfil conocido
        fig, ax = plt.subplots(figsize=(6, 4))
        valores_conocidos = [perfil_modificado[i] for i in range(len(generos)) if perfil_modificado[i] > 0]
        etiquetas_conocidas = [generos[i] for i in range(len(generos)) if perfil_modificado[i] > 0]
        ax.barh(etiquetas_conocidas, valores_conocidos, color='skyblue')
        ax.set_xlim(0, 5)
        ax.set_xlabel("Calificación")
        ax.set_title("Gustos conocidos")
        st.pyplot(fig)

# ============================================================
# 4. FUNCIONES DE RECOMENDACIÓN
# ============================================================
def recomendar_genero(perfil_usuario, df_usuarios, generos, k, indices_ocultos):
    perfil = np.array(perfil_usuario).flatten().reshape(1, -1)
    similitudes = cosine_similarity(perfil, df_usuarios.values)[0]
    usuarios_sim = list(zip(df_usuarios.index, similitudes))
    usuarios_sim.sort(key=lambda x: x[1], reverse=True)
    vecinos = usuarios_sim[:k]
    
    if indices_ocultos is None or len(indices_ocultos) == 0:
        no_calificados = [i for i, val in enumerate(perfil_usuario) if val == 0]
    else:
        no_calificados = indices_ocultos
    
    # 🔽 CORRECCIÓN AQUÍ 🔽
    if len(no_calificados) == 0:   # antes: if not no_calificados:
        return None, vecinos, {}
    
    puntajes = {}
    for idx in no_calificados:
        numerador = 0.0
        denominador = 0.0
        for nombre, sim in vecinos:
            calif_vecino = df_usuarios.loc[nombre, generos[idx]]
            if calif_vecino > 0:
                numerador += sim * calif_vecino
                denominador += abs(sim)
        puntaje = numerador / denominador if denominador > 0 else 0.0
        puntajes[generos[idx]] = round(puntaje, 2)
    
    genero_recomendado = max(puntajes, key=puntajes.get) if puntajes else None
    return genero_recomendado, vecinos, puntajes

# ============================================================
# 5. EJECUTAR RECOMENDACIÓN Y MOSTRAR RESULTADOS
# ============================================================
if recomendar:
    if len(generos_conocidos) == 0:
        st.error("El usuario no ha calificado ningún género. Por favor, introduce al menos una calificación >0.")
    else:
        with st.spinner("Calculando recomendación..."):
            recomendado, vecinos, puntajes = recomendar_genero(perfil_modificado, df_usuarios, generos, k, indices_ocultos)
        
        if recomendado is None:
            st.warning("El usuario ya ha calificado todos los géneros. No hay nada que recomendar.")
        else:
            st.success(f"🎉 **Género recomendado: {recomendado}** (puntaje estimado: {puntajes[recomendado]}/5)")
            
            # Mostrar vecinos más similares
            st.subheader("👥 Vecinos más cercanos")
            df_vecinos = pd.DataFrame(vecinos, columns=["Usuario", "Similitud Coseno"])
            df_vecinos["Similitud (%)"] = (df_vecinos["Similitud Coseno"] * 100).round(1)
            st.dataframe(df_vecinos, use_container_width=True)
            
            # Gráfico de similitudes
            fig, ax = plt.subplots()
            ax.barh(df_vecinos["Usuario"], df_vecinos["Similitud Coseno"], color='orange')
            ax.set_xlim(0, 1)
            ax.set_xlabel("Similitud coseno")
            ax.set_title("Top k usuarios más parecidos")
            st.pyplot(fig)
            
            # Puntajes estimados para géneros no calificados
            st.subheader("📈 Puntajes estimados para géneros no calificados")
            df_puntajes = pd.DataFrame(list(puntajes.items()), columns=["Género", "Puntaje Estimado"])
            df_puntajes = df_puntajes.sort_values("Puntaje Estimado", ascending=False)
            
            fig2, ax2 = plt.subplots()
            ax2.barh(df_puntajes["Género"], df_puntajes["Puntaje Estimado"], color='green')
            ax2.set_xlim(0, 5)
            ax2.set_xlabel("Puntaje estimado")
            ax2.set_title("Predicción de calificación para cada género desconocido")
            st.pyplot(fig2)
            
            # Explicación del cálculo
            with st.expander("📖 ¿Cómo se calculó la recomendación?"):
                st.markdown("""
                **1. Similitud coseno**  
                Cada usuario se representa como un vector de calificaciones (0 a 5).  
                La similitud entre dos usuarios es el coseno del ángulo entre sus vectores:  
                `cos(θ) = (A·B) / (||A|| ||B||)`  
                *   Valor cercano a 1 → gustos muy parecidos.  
                *   Valor 0 → sin relación.  
                
                **2. Selección de vecinos**  
                Se eligen los `k` usuarios con mayor similitud al usuario objetivo.
                
                **3. Estimación de puntajes**  
                Para cada género que el usuario objetivo no ha calificado, se calcula un promedio ponderado:  
                `puntaje = Σ (similitud_vecino * calificación_vecino) / Σ |similitud_vecino|`  
                Solo se consideran vecinos que hayan calificado ese género (>0).
                
                **4. Recomendación**  
                Se recomienda el género con el puntaje estimado más alto.
                """)
else:
    st.info("Configura el perfil del usuario en la barra lateral y haz clic en **Recomendar género**.")