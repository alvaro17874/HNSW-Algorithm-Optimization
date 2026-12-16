
import h5py
import hnswlib
import numpy as np
import time
from pathlib import Path

# Carga de datos
ruta = Path(__file__).resolve().parent / "datasets" / "sift-128-euclidean.hdf5"


# Ahora usamos vectores reales del BENCHMARK:
with h5py.File(ruta, "r") as archivo:
    datos = np.array(archivo["train"][:50000], dtype=np.float32)
    consultas = np.array(archivo["test"][:100], dtype=np.float32)

n, d = datos.shape
k = 10

# Construcción de HNSW
indice = hnswlib.Index(space="l2", dim=d)
indice.init_index(
    max_elements=n,
    M=16,
    ef_construction=200,
    random_seed=42
)

inicio = time.perf_counter()
indice.add_items(datos, num_threads=1)
tiempo_construccion = time.perf_counter() - inicio

# Búsqueda aproximada
indice.set_ef(200)

inicio = time.perf_counter()
resultados, _ = indice.knn_query(
    consultas, k=k, num_threads=1
)
tiempo_busqueda = time.perf_counter() - inicio

# Cálculo de vecinos exactos mediante fuerza bruta
exactos = []

for consulta in consultas:
    distancias = np.sum((datos - consulta) ** 2, axis=1)
    vecinos = np.argpartition(distancias, k - 1)[:k]
    exactos.append(vecinos)

# Cálculo de Recall@10
recall = np.mean([
    len(set(resultados[i]) & set(exactos[i])) / k
    for i in range(len(consultas))
])

# Resultados
print("RESULTADOS SIFT-128")
print(f"Vectores: {n}")
print(f"Dimensionalidad: {d}")
print(f"Consultas: {len(consultas)}")
print(f"Tiempo de construcción: {tiempo_construccion:.4f} s")
print(f"Tiempo de búsqueda: {tiempo_busqueda / len(consultas) * 1000:.4f} ms/consulta")
print(f"Recall@10: {recall:.4f}")
