
import numpy as np
import hnswlib
import time


# 1. Configuración del experimento
n = 10000
d = 128
num_consultas = 500
k = 10

M = 16
ef_construction = 200
valores_ef = [10, 25, 50, 100, 200, 400]

rng = np.random.default_rng(42)

# 2. Generar los datos y las consultas
datos = rng.random((n, d)).astype(np.float32)
consultas = rng.random((num_consultas, d)).astype(np.float32)

# 3. Construir el índice HNSW una sola vez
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

print(f"Tiempo de construcción: {tiempo_construccion:.4f} s")


# 4. Calcular los vecinos exactos mediante fuerza bruta
# Se calculan una única vez, ya que las consultas no cambian.
vecinos_exactos = []

for consulta in consultas:
    distancias = np.sum((datos - consulta) ** 2, axis=1)

    # Seleccionar los k vecinos con menor distancia
    exactos = np.argpartition(distancias, k - 1)[:k]
    vecinos_exactos.append(exactos)


# 5. Evaluar distintos valores de ef_search
print("\nRESULTADOS")
print("-" * 47)
print(f"{'ef_search':<12}{'Recall@10':<15}{'Tiempo (ms)':<15}")
print("-" * 47)

for ef in valores_ef:

    indice.set_ef(ef)

    # Calentamiento antes de medir
    indice.knn_query(consultas[:20], k=k, num_threads=1)

    # Repetimos la medición para reducir fluctuaciones
    tiempos = []

    for repeticion in range(5):
        inicio = time.perf_counter()

        etiquetas, _ = indice.knn_query(
            consultas, k=k, num_threads=1
        )

        tiempo_total = time.perf_counter() - inicio
        tiempo_medio_ms = tiempo_total / num_consultas * 1000

        tiempos.append(tiempo_medio_ms)

    # Utilizamos la mediana de los tiempos
    tiempo_medio = np.median(tiempos)

    # Calcular Recall@10 medio
    recalls = []

    for i in range(num_consultas):
        comunes = np.intersect1d(
            etiquetas[i],
            vecinos_exactos[i]
        )

        recalls.append(len(comunes) / k)

    recall_medio = np.mean(recalls)

    print(f"{ef:<12}{recall_medio:<15.4f}{tiempo_medio:<15.4f}")
