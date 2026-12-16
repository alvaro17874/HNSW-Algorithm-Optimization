
import numpy as np
import hnswlib
import time

# Configuración
n = 10000
d = 128
num_consultas = 500
k = 10

valores_M = [8, 16, 32]
ef_construction = 200
ef_search = 200

rng = np.random.default_rng(42)

datos = rng.random((n, d)).astype(np.float32)
consultas = rng.random((num_consultas, d)).astype(np.float32)

# Vecinos exactos para evaluar Recall@10
vecinos_exactos = []

for consulta in consultas:
    distancias = np.sum((datos - consulta) ** 2, axis=1)
    exactos = np.argpartition(distancias, k - 1)[:k]
    vecinos_exactos.append(exactos)


print("RESULTADOS")
print("-" * 65)
print(f"{'M':<8}{'Construcción (s)':<19}"
      f"{'Recall@10':<15}{'Tiempo (ms)':<15}")
print("-" * 65)

# Construimos y evaluamos un índice diferente para cada M
for M in valores_M:

    indice = hnswlib.Index(space="l2", dim=d)

    indice.init_index(
        max_elements=n,
        M=M,
        ef_construction=ef_construction,
        random_seed=42
    )

    # Medir tiempo de construcción
    inicio = time.perf_counter()

    indice.add_items(datos, num_threads=1)

    tiempo_construccion = time.perf_counter() - inicio

    # Configurar búsqueda
    indice.set_ef(ef_search)

    # Calentamiento
    indice.knn_query(consultas[:20], k=k, num_threads=1)

    # Medir tiempo de búsqueda 5 veces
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

    # Calcular Recall@10
    recalls = []

    for i in range(num_consultas):
        comunes = np.intersect1d(
            etiquetas[i], vecinos_exactos[i]
        )
        recalls.append(len(comunes) / k)

    recall_medio = np.mean(recalls)

    print(f"{M:<8}{tiempo_construccion:<19.4f}"
          f"{recall_medio:<15.4f}{tiempo_medio:<15.4f}")
