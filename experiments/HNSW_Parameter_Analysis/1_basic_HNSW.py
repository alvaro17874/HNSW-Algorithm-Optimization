import numpy as np
import hnswlib
import time


def main():
    # Generamos 10.000 vectores de 128 dimensiones uniformes en [0, 1).
    # float32 es el tipo de datos utilizado por hnswlib.
    rng = np.random.default_rng(42)
    datos = rng.random((10000, 128)).astype(np.float32)
    ids = np.arange(len(datos))
    # Evaluamos 500 consultas independientes con la misma semilla fija.
    consulta = rng.random((500, 128)).astype(np.float32)
    k = 10

    # Creamos el índice: "l2" devuelve la distancia euclídea AL CUADRADO.
    indice = hnswlib.Index(space="l2", dim=128)
    indice.init_index(
        max_elements=len(datos),
        M=16,                # Controla el número de conexiones del grafo.
        ef_construction=200, # Controla la exploración durante la construcción.
        random_seed=42,      # Fijamos también la aleatoriedad del índice.
    )
    # Un solo hilo hace reproducible el orden de inserción.
    inicio_construccion = time.perf_counter()

    indice.add_items(datos, ids, num_threads=1)

    fin_construccion = time.perf_counter()

    print(
        f"Tiempo de construcción: "
        f"{fin_construccion - inicio_construccion:.4f} s"
    )

    # ef controla la exploración durante la búsqueda; debe ser al menos k.
    indice.set_ef(200)

    # AQUI SE EJECUTA HNSW EN LA BIBLIOTECA:
    inicio = time.perf_counter()

    etiquetas, distancias = indice.knn_query(
        consulta, k=k, num_threads=1
    )

    fin = time.perf_counter()

    tiempo_total = fin - inicio
    tiempo_medio_ms = (tiempo_total / len(consulta)) * 1000

    print(f"Tiempo medio por consulta: {tiempo_medio_ms:.4f} ms")
    # La salida tiene una fila por consulta y k columnas.

    # Fuerza bruta y cálculo de Recall@k para las 500 consultas.
    tiempo_bruta = 0.0
    recalls = []

    for i in range(len(consulta)):
        # Calculamos las distancias euclídeas al cuadrado a todos los datos.
        inicio_fb = time.perf_counter()

        distancias_todas = np.sum((datos - consulta[i]) ** 2, axis=1)
        vecinos_exactos = np.argsort(distancias_todas)[:k]

        tiempo_bruta += time.perf_counter() - inicio_fb
        vecinos_hnsw = etiquetas[i]

        # Recall@k: fracción de vecinos exactos recuperados, sin importar el orden.
        comunes = np.intersect1d(vecinos_hnsw, vecinos_exactos)
        recalls.append(len(comunes) / k)


    tiempo_medio_bruta_ms = tiempo_bruta / len(consulta) * 1000
    print(f"Tiempo medio fuerza bruta: {tiempo_medio_bruta_ms:.4f} ms")
    speedup = tiempo_medio_bruta_ms / tiempo_medio_ms
    print(f"Aceleración de HNSW: {speedup:.2f}x")

    # Mostramos la media final una vez evaluadas todas las consultas.
    print(f"Consultas evaluadas: {len(consulta)}")
    print(f"Recall@{k} medio: {np.mean(recalls):.4f}")



if __name__ == "__main__":
    main()
