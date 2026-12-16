
import h5py
import hnswlib
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

# Parámetros
k = 10
valores_ef = [10, 25, 50, 100, 200, 400]
repeticiones = 3

carpeta = Path(__file__).resolve().parent
ruta_datos = carpeta / "datasets" / "sift-128-euclidean.hdf5"
ruta_indice = carpeta / "indice_sift128.bin"

carpeta_graficas = carpeta / "graficas"
carpeta_graficas.mkdir(exist_ok=True)

# Carga del benchmark
with h5py.File(ruta_datos, "r") as archivo:
    consultas = np.array(archivo["test"], dtype=np.float32)
    exactos = np.array(archivo["neighbors"][:, :k])

# Cargar índice previamente construido
indice = hnswlib.Index(space="l2", dim=128)
indice.load_index(str(ruta_indice))

# Resultados
recalls = []
tiempos_busqueda = []
qps_valores = []

print("\nRESULTADOS SIFT-128")
print("ef_search | Recall@10 | ms/consulta | QPS")
print("-" * 55)

for ef in valores_ef:

    indice.set_ef(ef)

    # Calentamiento
    indice.knn_query(
        consultas[:100], k=k, num_threads=1
    )

    tiempos = []
    recall = None

    for rep in range(repeticiones):

        inicio = time.perf_counter()

        resultados, _ = indice.knn_query(
            consultas,
            k=k,
            num_threads=1
        )

        tiempo = time.perf_counter() - inicio
        tiempos.append(tiempo)

        if recall is None:
            coincidencias = np.any(
                resultados[:, :, None] == exactos[:, None, :],
                axis=2
            )

            recall = np.sum(coincidencias) / (
                len(consultas) * k
            )

    tiempo_total = np.median(tiempos)

    tiempo_ms = tiempo_total / len(consultas) * 1000
    qps = len(consultas) / tiempo_total

    recalls.append(recall)
    tiempos_busqueda.append(tiempo_ms)
    qps_valores.append(qps)

    print(
        f"{ef:9d} | {recall:.4f}    | "
        f"{tiempo_ms:.4f}      | {qps:.2f}"
    )

# -------------------------------------------------
# GRÁFICA 1: RECALL FRENTE A QPS
# -------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    recalls,
    qps_valores,
    marker="o",
    linewidth=2,
    label="HNSW original"
)

for ef, recall, qps in zip(
    valores_ef, recalls, qps_valores
):
    ax.annotate(
        f"ef={ef}",
        (recall, qps),
        xytext=(5, 5),
        textcoords="offset points",
        fontsize=8
    )

ax.set_xlabel("Recall@10")
ax.set_ylabel("Queries per second (QPS)")
ax.set_title("SIFT-128 - Recall vs QPS")
ax.set_yscale("log")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()

fig.tight_layout()

fig.savefig(
    carpeta_graficas / "sift128_ef_recall_qps.png",
    dpi=300
)
fig.savefig(
    carpeta_graficas / "sift128_ef_recall_qps.pdf"
)

# -------------------------------------------------
# GRÁFICA 2: RECALL FRENTE A EF_SEARCH
# -------------------------------------------------

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.plot(
    valores_ef,
    recalls,
    marker="o",
    linewidth=2
)

ax2.set_xlabel("ef_search")
ax2.set_ylabel("Recall@10")
ax2.set_title("SIFT-128 - Influencia de ef_search")
ax2.grid(True, linestyle="--", alpha=0.4)

fig2.tight_layout()

fig2.savefig(
    carpeta_graficas / "sift128_ef_recall.png",
    dpi=300
)
fig2.savefig(
    carpeta_graficas / "sift128_ef_recall.pdf"
)

# Mostrar ambas gráficas
plt.show()

print("\nGráficas guardadas en:", carpeta_graficas)

