
import numpy as np
import hnswlib
import time

# Configuración
n = 10000
d = 128
num_consultas = 500
k = 10

M = 16
ef_search = 200
valores_ef_construction = [50, 100, 200, 400]

rng = np.random.default_rng(42)

datos = rng.random((n, d)).astype(np.float32)
consultas = rng.random((num_consultas, d)).astype(np.float32)

# Calcular los vecinos exactos una sola vez
vecinos_exactos = []

for consulta in consultas:
    distancias = np.sum((datos - consulta) ** 2, axis=1)
    exactos = np.argpartition(distancias, k - 1)[:k]
    vecinos_exactos.append(exactos)

print("RESULTADOS")
print("-" * 78)
print(
    f"{'ef_construction':<19}"
    f"{'Construcción (s)':<19}"
    f"{'Recall@10':<15}"
    f"{'Tiempo (ms)':<15}"
)
print("-" * 78)

for ef_construction in valores_ef_construction:

    # Crear un índice diferente para cada configuración
    indice = hnswlib.Index(space="l2", dim=d)

    indice.init_index(
        max_elements=n,
        M=M,
        ef_construction=ef_construction,
        random_seed=42
    )

    # Medir el tiempo de construcción
    inicio = time.perf_counter()

    indice.add_items(datos, num_threads=1)

    tiempo_construccion = time.perf_counter() - inicio

    # Mantener la búsqueda con ef_search = 200
    indice.set_ef(ef_search)

    # Calentamiento
    indice.knn_query(consultas[:20], k=k, num_threads=1)

    # Medir el tiempo medio de búsqueda
    tiempos = []

    for repeticion in range(5):
        inicio = time.perf_counter()

        etiquetas, _ = indice.knn_query(
            consultas, k=k, num_threads=1
        )

        tiempo_total = time.perf_counter() - inicio

        tiempos.append(
            tiempo_total / num_consultas * 1000
        )

    tiempo_medio = np.median(tiempos)

    # Calcular Recall@10 medio
    recalls = []

    for i in range(num_consultas):
        comunes = np.intersect1d(
            etiquetas[i], vecinos_exactos[i]
        )

        recalls.append(len(comunes) / k)

    recall_medio = np.mean(recalls)

    print(
        f"{ef_construction:<19}"
        f"{tiempo_construccion:<19.4f}"
        f"{recall_medio:<15.4f}"
        f"{tiempo_medio:<15.4f}"
    )
