
# ============================================================
# PROYECTO FINAL — SIMULACIÓN MOD600
# Estudiante: TAMAYO SAUCEDO FRANCO ALEXANDER
# Proyecto: PROYECTO 25 — SERVIDOR DE BACKUP INCREMENTAL
# Empresa: DataSecure Bolivia
# ============================================================

# ============================================================
# FASE 1: IMPORTACIÓN DE HERRAMIENTAS
# ============================================================

import simpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import random
import os

# ============================================================
# FASE 2: CONFIGURACIÓN DE REPRODUCIBILIDAD
# ============================================================

SEMILLA_GLOBAL = 42

N_REPLICAS = 1000
N_SERVIDORES = 50

VENTANA_BACKUP = 360  # 6 horas en minutos

ANCHO_BASE = 500
VOLUMEN_MEDIO = 20

TIEMPO_MEDIO = 8.6
TIEMPO_DESVIACION = 2

VOLUMEN_DESVIACION = 4

random.seed(SEMILLA_GLOBAL)
np.random.seed(SEMILLA_GLOBAL)

print("Semilla inicial:", SEMILLA_GLOBAL)


# ============================================================
# FASE 3: CARGA Y AJUSTE DE DATOS REALES
# ============================================================

def cargar_datos():

    archivo = "datos_http_referencia.csv"

    if not os.path.exists(archivo):
        print("No se encontró el archivo CSV.")
        return

    df = pd.read_csv(archivo)

    print("\nDATOS CARGADOS")
    print("Cantidad de registros:", len(df))

    print(df.head())

    columnas = [
        "inter_arrival_time_sec",
        "service_time_ms"
    ]

    for columna in columnas:

        datos = pd.to_numeric(
            df[columna],
            errors="coerce"
        )

        datos = datos[
            (datos > 0) & np.isfinite(datos)
        ].dropna()

        if len(datos) > 5:

            loc, scale = stats.expon.fit(
                datos,
                floc=0
            )

            resultado = stats.kstest(
                datos,
                "expon",
                args=(loc, scale)
            )

            print("\nVariable:", columna)
            print("Escala:", round(scale, 4))
            print("Estadístico K-S:",
                  round(resultado.statistic, 4))
            print("Valor p:",
                  round(resultado.pvalue, 4))

    print("\nNOTA: Los registros HTTP son datos")
    print("complementarios, no mediciones de backups.")


# ============================================================
# FASE 4: DEFINICIÓN DEL MODELO SIMPY
# ============================================================

ESCENARIOS = {

    "Actual_500Mbps": {
        "ancho": 500,
        "compresion": 0
    },

    "Ampliacion_800Mbps": {
        "ancho": 800,
        "compresion": 0
    },

    "Compresion_40": {
        "ancho": 500,
        "compresion": 0.40
    }

}


def proceso_backup(
    env,
    nombre,
    servidor,
    tiempo_servicio
):

    llegada = env.now

    with servidor.request() as solicitud:

        yield solicitud

        inicio = env.now

        yield env.timeout(tiempo_servicio)

        fin = env.now

    return {

        "servidor": nombre,

        "llegada": llegada,

        "inicio": inicio,

        "fin": fin,

        "espera": inicio - llegada,

        "servicio": fin - inicio,

        "total": fin - llegada,

        "exito": fin <= VENTANA_BACKUP

    }


# ============================================================
# FASE 5: EJECUCIÓN DE UNA RÉPLICA
# ============================================================

def ejecutar_replica(
    numero_replica,
    semilla_replica,
    nombre_escenario,
    parametros
):

    random.seed(semilla_replica)

    rng = np.random.default_rng(
        semilla_replica
    )

    env = simpy.Environment()

    servidor = simpy.Resource(
        env,
        capacity=1
    )

    ancho = parametros["ancho"]

    compresion = parametros["compresion"]

    procesos = []

    tiempos = []

    volumenes = []

    for i in range(N_SERVIDORES):

        tiempo_base = max(
            0.1,
            rng.normal(
                TIEMPO_MEDIO,
                TIEMPO_DESVIACION
            )
        )

        volumen = max(
            0.1,
            rng.normal(
                VOLUMEN_MEDIO,
                VOLUMEN_DESVIACION
            )
        )

        # Ajuste por volumen, ancho de banda
        # y porcentaje de compresión.

        factor = (
            (volumen / VOLUMEN_MEDIO)
            * (ANCHO_BASE / ancho)
            * (1 - compresion)
        )

        tiempo_servicio = tiempo_base * factor

        volumenes.append(volumen)

        tiempos.append(tiempo_servicio)

        proceso = env.process(

            proceso_backup(
                env,
                f"Servidor_{i+1}",
                servidor,
                tiempo_servicio
            )

        )

        procesos.append(proceso)

    env.run()

    registros = [
        proceso.value
        for proceso in procesos
    ]

    tiempo_total = max(
        r["fin"] for r in registros
    )

    exitosos = sum(
        r["exito"] for r in registros
    )

    fallidos = N_SERVIDORES - exitosos

    return {

        "replica": numero_replica,

        "escenario": nombre_escenario,

        "tiempo_total_min": tiempo_total,

        "tiempo_total_horas": tiempo_total / 60,

        "backups_exitosos": exitosos,

        "backups_fallidos": fallidos,

        "porcentaje_fallidos":
            fallidos / N_SERVIDORES * 100,

        "volumen_promedio":
            np.mean(volumenes),

        "ventana_cumplida":
            tiempo_total <= VENTANA_BACKUP,

        "servicio_promedio":
            np.mean(tiempos)

    }


# ============================================================
# FASE 6: BUCLE DE RÉPLICAS
# ============================================================

def ejecutar_experimento():

    resultados = []

    for indice, (nombre, parametros) in enumerate(
        ESCENARIOS.items()
    ):

        print("\nEjecutando:", nombre)

        for i in range(N_REPLICAS):

            semilla = (
                SEMILLA_GLOBAL
                + i * 1000
                + indice * 100000
            )

            resultado = ejecutar_replica(
                i + 1,
                semilla,
                nombre,
                parametros
            )

            resultados.append(resultado)

        print("Réplicas completadas:", N_REPLICAS)

    df = pd.DataFrame(resultados)

    os.makedirs("resultados", exist_ok=True)

    df.to_csv(
        "resultados/resultados_replicas.csv",
        index=False
    )

    return df


# ============================================================
# FASE 7: INTERVALO DE CONFIANZA DEL 95%
# ============================================================

def analisis_estadistico(df):

    resultados = []

    for escenario, grupo in df.groupby("escenario"):

        datos = grupo[
            "tiempo_total_horas"
        ].to_numpy()

        n = len(datos)

        media = np.mean(datos)

        desviacion = np.std(
            datos,
            ddof=1
        )

        margen = stats.t.ppf(
            0.975,
            n - 1
        ) * desviacion / np.sqrt(n)

        fallos = grupo[
            "porcentaje_fallidos"
        ].mean()

        cumplimiento = (
            grupo["ventana_cumplida"].mean()
            * 100
        )

        resultados.append({

            "escenario": escenario,

            "media_horas": media,

            "desviacion": desviacion,

            "IC95_inferior": media - margen,

            "IC95_superior": media + margen,

            "fallos_promedio_pct": fallos,

            "cumplimiento_pct": cumplimiento

        })

    resumen = pd.DataFrame(resultados)

    resumen.to_csv(
        "resultados/resumen_escenarios.csv",
        index=False
    )

    print("\nRESULTADOS ESTADÍSTICOS")

    print(resumen.to_string(index=False))

    return resumen


# ============================================================
# FASE 8: VISUALIZACIÓN
# ============================================================

def generar_graficos(df, resumen):

    os.makedirs("graficos", exist_ok=True)

    escenarios = list(ESCENARIOS.keys())

    etiquetas = [
        "Actual 500 Mbps",
        "800 Mbps",
        "Compresion 40%"
    ]

    # GRÁFICO 1: COMPARACIÓN DE TIEMPOS

    plt.figure(figsize=(10, 6))

    datos = [
        df[
            df["escenario"] == e
        ]["tiempo_total_horas"]
        for e in escenarios
    ]

    plt.boxplot(
    datos,
    tick_labels=etiquetas
)

    plt.axhline(
        6,
        linestyle="--",
        color="red",
        label="Ventana de 6 horas"
    )

    plt.ylabel("Tiempo (horas)")

    plt.title(
        "Comparación de tiempos de backup"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "graficos/comparacion_tiempos.png"
    )

    plt.show()

    # GRÁFICO 2: HISTOGRAMA

    plt.figure(figsize=(10, 6))

    for escenario, etiqueta in zip(
        escenarios,
        etiquetas
    ):

        plt.hist(
            df[
                df["escenario"] == escenario
            ]["tiempo_total_horas"],
            bins=30,
            alpha=0.5,
            label=etiqueta
        )

    plt.axvline(
        6,
        linestyle="--",
        color="red"
    )

    plt.xlabel("Tiempo (horas)")

    plt.ylabel("Frecuencia")

    plt.title(
        "Distribución de tiempos de backup"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "graficos/histograma_tiempos.png"
    )

    plt.show()

    # GRÁFICO 3: PORCENTAJE DE FALLOS

    plt.figure(figsize=(10, 6))

    plt.bar(
        etiquetas,
        resumen["fallos_promedio_pct"]
    )

    plt.axhline(
        1,
        linestyle="--",
        color="red",
        label="Objetivo menor al 1%"
    )

    plt.ylabel("Backups fallidos (%)")

    plt.title(
        "Porcentaje de backups fallidos"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "graficos/porcentaje_fallos.png"
    )

    plt.show()


# ============================================================
# FASE 9: CONCLUSIÓN EJECUTIVA
# ============================================================

def conclusion_ejecutiva(resumen):

    mejor = resumen.sort_values(
        "media_horas"
    ).iloc[0]

    print("\n" + "=" * 60)

    print("RECOMENDACIÓN A GERENCIA")

    print("=" * 60)

    print(
        "Mejor escenario:",
        mejor["escenario"]
    )

    print(
        "Tiempo promedio:",
        round(mejor["media_horas"], 2),
        "horas"
    )

    print(
        "Intervalo de confianza 95%:",
        round(mejor["IC95_inferior"], 2),
        "-",
        round(mejor["IC95_superior"], 2)
    )

    print(
        "Porcentaje de fallos:",
        round(mejor["fallos_promedio_pct"], 2),
        "%"
    )

    if (
        mejor["media_horas"] < 6
        and mejor["fallos_promedio_pct"] < 1
    ):

        print(
            "\nRECOMENDACIÓN: Implementar la alternativa"
            " que presenta el menor tiempo promedio y"
            " cumple los objetivos establecidos."
        )

    else:

        print(
            "\nRECOMENDACIÓN: Se necesita una mejora"
            " adicional para cumplir los objetivos."
        )

    print("=" * 60)


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

if __name__ == "__main__":

    print("\nPROYECTO 25")
    print("SIMULACIÓN DE SERVIDOR DE BACKUPS")
    print("DATASECURE BOLIVIA")

    cargar_datos()

    # Ejecutar las réplicas

    df = ejecutar_experimento()

    # Análisis estadístico

    resumen = analisis_estadistico(df)

    # Generar gráficos

    generar_graficos(
        df,
        resumen
    )

    # Conclusión

    conclusion_ejecutiva(resumen)

    print("\nSIMULACIÓN FINALIZADA")
