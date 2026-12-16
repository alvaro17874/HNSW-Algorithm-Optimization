
import numpy as np
import hnswlib
import time
import os
import tempfile


# Configuración común
k = 10
num_consultas = 500
M = 16
ef_construction = 200
ef_search = 200


def evaluar(datos, consultas):
    n, d = datos.shape

    # Asegurar el formato requerido por hnswlib
    datos = np.ascontiguousarray(datos, dtype=np.float32)
    consultas = np.ascontiguousarray(
        consultas, dtype=np.float32
    )

    # Construir el índice
    indice = hnswlib.Index(space="l2", dim=d)

    indice.init_index(
        max_elements=n,
        M=M,
        ef_construction=ef_construction,
        random_seed=42
    )

    inicio = time.perf_counter()
    indice.add_items(datos, num_threads=1)
    tiempo_construccion = time.perf_counter() - inicio

    indice.set_ef(ef_search)

    # Medir el tamaño del índice guardado en disco
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = os.path.join(carpeta, "indice.bin")
        indice.save_index(ruta)
        tamano_mb = os.path.getsize(ruta) / (1024 ** 2)

    # Calcular los vecinos exactos
    exactos = []

    for consulta in consultas:
        distancias = np.sum(
            (datos - consulta) ** 2, axis=1
        )
        vecinos = np.argpartition(
            distancias, k - 1
        )[:k]
        exactos.append(vecinos)

    # Calentamiento
    indice.knn_query(
        consultas[:20], k=k, num_threads=1
    )

    # Medir el tiempo de búsqueda cinco veces
    tiempos = []

    for _ in range(5):
        inicio = time.perf_counter()

        etiquetas, _ = indice.knn_query(
            consultas, k=k, num_threads=1
        )

        tiempo = time.perf_counter() - inicio
        tiempos.append(
            tiempo / len(consultas) * 1000
        )

    tiempo_busqueda = np.median(tiempos)

    # Recall@10 medio
    recalls = []

    for i in range(len(consultas)):
        comunes = np.intersect1d(
            etiquetas[i], exactos[i]
        )
        recalls.append(len(comunes) / k)

    recall = np.mean(recalls)

    return (
        tiempo_construccion,
        tiempo_busqueda,
        recall,
        tamano_mb
    )


def imprimir_resultado(valor, resultado):
    construccion, busqueda, recall, tamano = resultado

    print(
        f"{valor:<10}"
        f"{construccion:<19.4f}"
        f"{busqueda:<17.4f}"
        f"{recall:<14.4f}"
        f"{tamano:<14.2f}"
    )


def imprimir_cabecera(nombre):
    print(f"\n{nombre}")
    print("-" * 75)
    print(
        f"{'Valor':<10}"
        f"{'Construcción (s)':<19}"
        f"{'Búsqueda (ms)':<17}"
        f"{'Recall@10':<14}"
        f"{'Índice (MB)':<14}"
    )
    print("-" * 75)


# EXPERIMENTO 1: Número de vectores
rng_datos = np.random.default_rng(42)
rng_consultas = np.random.default_rng(43)

datos = rng_datos.random(
    (50000, 128)
).astype(np.float32)

consultas = rng_consultas.random(
    (num_consultas, 128)
).astype(np.float32)

imprimir_cabecera("EXPERIMENTO 1: NÚMERO DE VECTORES")

for n in [1000, 10000, 50000]:
    resultado = evaluar(datos[:n], consultas)
    imprimir_resultado(n, resultado)


# EXPERIMENTO 2: Dimensionalidad
rng_datos = np.random.default_rng(42)
rng_consultas = np.random.default_rng(43)

datos = rng_datos.random(
    (10000, 256)
).astype(np.float32)

consultas = rng_consultas.random(
    (num_consultas, 256)
).astype(np.float32)

imprimir_cabecera("EXPERIMENTO 2: DIMENSIONALIDAD")

for d in [16, 64, 128, 256]:
    resultado = evaluar(
        datos[:, :d],
        consultas[:, :d]
    )
    imprimir_resultado(d, resultado)
