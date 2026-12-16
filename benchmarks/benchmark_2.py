
import h5py
import hnswlib
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

# Configuración
M = 16
ef_construction = 200
ef_search = 200
k = 10
repeticiones = 3

RECONSTRUIR_INDICE = False

carpeta = Path(__file__).resolve().parent
ruta_datos = carpeta / "datasets" / "sift-128-euclidean.hdf5"
ruta_indice = carpeta / "indice_sift128.bin"

carpeta_graficas = carpeta / "graficas"
carpeta_graficas.mkdir(exist_ok=True)

# Carga del benchmark
with h5py.File(ruta_datos, "r") as archivo:
    n, d = archivo["train"].shape
    consultas = np.array(archivo["test"], dtype=np.float32)
    exactos = np.array(archivo["neighbors"][:, :k])

    if RECONSTRUIR_INDICE:
        datos = np.array(archivo["train"], dtype=np.float32)

# Inicialización
indice = hnswlib.Index(space="l2", dim=d)

if RECONSTRUIR_INDICE:

    indice.init_index(
        max_elements=n,
        M=M,
        ef_construction=ef_construction,
        random_seed=42
    )

    inicio = time.perf_counter()
    indice.add_items(datos, num_threads=1)
    tiempo_construccion = time.perf_counter() - inicio

    indice.save_index(str(ruta_indice))

else:
    indice.load_index(str(ruta_indice))
    tiempo_construccion = None

tamano_indice = ruta_indice.stat().st_size / (1024 ** 2)

# Búsqueda
indice.set_ef(ef_search)

# Calentamiento
indice.knn_query(consultas[:100], k=k, num_threads=1)

tiempos = []
recall = None

for rep in range(repeticiones):

    inicio = time.perf_counter()

    resultados, _ = indice.knn_query(
        consultas, k=k, num_threads=1
    )

    tiempo = time.perf_counter() - inicio
    tiempos.append(tiempo)

    if recall is None:
        coincidencias = np.any(
            resultados[:, :, None] == exactos[:, None, :],
            axis=2
        )
        recall = np.sum(coincidencias) / (len(consultas) * k)

tiempo_total = np.median(tiempos)
tiempo_ms = tiempo_total / len(consultas) * 1000
qps = len(consultas) / tiempo_total

# Resultados
print("\nRESULTADOS SIFT-128 COMPLETO")
print(f"Vectores: {n}")
print(f"Dimensionalidad: {d}")
print(f"Consultas: {len(consultas)}")
print(f"M: {M}")
print(f"ef_construction: {ef_construction}")
print(f"ef_search: {ef_search}")
print(f"k: {k}")

if tiempo_construccion is not None:
    print(f"Construcción: {tiempo_construccion:.4f} s")
else:
    print("Construcción: índice cargado previamente")

print(f"Búsqueda: {tiempo_ms:.4f} ms/consulta")
print(f"Recall@10: {recall:.4f}")
print(f"QPS: {qps:.2f}")
print(f"Tamaño del índice: {tamano_indice:.2f} MB")
