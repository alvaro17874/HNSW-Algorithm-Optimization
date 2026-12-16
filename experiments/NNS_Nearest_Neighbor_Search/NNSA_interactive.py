import heapq
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

# ==========================================
# 1. DATOS Y CONSTRUCCIÓN DEL ÍNDICE
# ==========================================

rng = np.random.default_rng(42)
X = rng.uniform(0, 10, size=(45, 2))

# ----------------------------------------------------------
# 1.1. Definición de los nodos del árbol
# ----------------------------------------------------------

# Cada nodo representa una región rectangular.
class Nodo:
    def __init__(self, indices):
        self.indices = np.asarray(indices)
        puntos = X[self.indices]
        self.minimo = puntos.min(axis=0)
        self.maximo = puntos.max(axis=0)
        self.izq = None
        self.der = None

# ----------------------------------------------------------
# 1.2. Construcción recursiva del árbol
# ----------------------------------------------------------

def construir(indices, hoja=4):
    nodo = Nodo(indices)

    if len(indices) <= hoja:
        return nodo

    # Dividir por la dimensión con mayor extensión
    eje = np.argmax(nodo.maximo - nodo.minimo)
    orden = sorted(indices, key=lambda i: X[i, eje])
    medio = len(orden) // 2

    nodo.izq = construir(orden[:medio], hoja)
    nodo.der = construir(orden[medio:], hoja)
    return nodo

raiz = construir(list(range(len(X))))

# Distancia mínima entre q y una región rectangular.
def distancia_region(q, nodo):
    diferencia = np.maximum(
        0, np.maximum(nodo.minimo - q, q - nodo.maximo)
    )
    return np.linalg.norm(diferencia)

# ==========================================
# 2. ALGORITMO DE BÚSQUEDA
# ==========================================

class NNSA:
    def __init__(self, q, k):
        self.q = np.asarray(q, dtype=float)
        self.k = int(k)
        self.cola = []
        self.mejores = []
        self.visitados = set()
        self.calculos = 0
        self.regiones = 0
        self.terminado = False
        self.mensaje = "Búsqueda inicializada"

        # --------------------------------------------------
        # INICIALIZACIÓN DE LOS CANDIDATOS
        # --------------------------------------------------

        # Inicializar con k objetos aleatorios
        iniciales = rng.choice(len(X), size=self.k,
                               replace=False)

        for i in iniciales:
            self.evaluar(int(i))

        # Cola de prioridad: (distancia mínima, contador, nodo)
        self.contador = 0
        self.insertar_region(raiz)

    @property
    def radio(self):
        if len(self.mejores) < self.k:
            return float("inf")
        return self.mejores[-1][0]

    def evaluar(self, i):
        if i in self.visitados:
            return

        self.visitados.add(i)
        d = float(np.linalg.norm(X[i] - self.q))
        self.calculos += 1

        self.mejores.append((d, i))
        self.mejores.sort()
        self.mejores = self.mejores[:self.k]

    def insertar_region(self, nodo):
        cota = distancia_region(self.q, nodo)

        if cota <= self.radio:
            self.contador += 1
            heapq.heappush(
                self.cola, (cota, self.contador, nodo)
            )

    def paso(self):
        if self.terminado:
            return

        # Si la región más prometedora ya no puede mejorar los resultados, entonces: terminar.
        if not self.cola or self.cola[0][0] > self.radio:
            self.terminado = True
            self.mensaje = "Búsqueda terminada"
            return

        cota, _, nodo = heapq.heappop(self.cola)
        self.regiones += 1

        if nodo.izq is None:
            # Nodo hoja: evaluar sus objetos
            antes = self.calculos
            for i in nodo.indices:
                self.evaluar(int(i))

            nuevos = self.calculos - antes
            self.mensaje = f"Hoja explorada: {nuevos} distancias"

        else:
            # Nodo interno: incorporar regiones candidatas
            self.insertar_region(nodo.izq)
            self.insertar_region(nodo.der)
            self.mensaje = "Región dividida en dos subregiones"

    def ejecutar(self):
        while not self.terminado:
            self.paso()

# ==========================================
# 3. INTERFAZ GRÁFICA INTERACTIVA
# ==========================================

q_inicial = np.array([5.0, 5.0])
busqueda = NNSA(q_inicial, 3)

fig, ax = plt.subplots(figsize=(9, 7))
plt.subplots_adjust(bottom=0.27, top=0.91)

ax_k = plt.axes((0.20, 0.17, 0.60, 0.035))
slider_k = Slider(ax_k, "k", 1, 10, valinit=3, valstep=1)

ax_paso = plt.axes((0.08, 0.06, 0.25, 0.065))
ax_todo = plt.axes((0.38, 0.06, 0.25, 0.065))
ax_reset = plt.axes((0.68, 0.06, 0.25, 0.065))

btn_paso = Button(ax_paso, "Siguiente paso")
btn_todo = Button(ax_todo, "Ejecutar todo")
btn_reset = Button(ax_reset, "Reiniciar")

def dibujar_particiones(nodo):
    if nodo.izq is None:
        return

    for hijo in [nodo.izq, nodo.der]:
        ancho = hijo.maximo - hijo.minimo
        rect = plt.Rectangle(
            hijo.minimo, ancho[0], ancho[1],
            fill=False, edgecolor="gray",
            linewidth=0.7, alpha=0.25
        )
        ax.add_patch(rect)
        dibujar_particiones(hijo)

def dibujar():
    ax.clear()
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 10.5)
    ax.set_aspect("equal")
    ax.set_title("NNSA - Búsqueda de vecinos cercanos")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(alpha=0.12)

    dibujar_particiones(raiz)

    # Todos los datos
    ax.scatter(X[:, 0], X[:, 1],
               c="lightgray", edgecolors="gray",
               s=65, zorder=2)

    # Puntos cuya distancia ya se ha evaluado
    if busqueda.visitados:
        inds = list(busqueda.visitados)
        ax.scatter(X[inds, 0], X[inds, 1],
                   c="cornflowerblue", s=70, zorder=3)

    # k mejores candidatos actuales
    for d, i in busqueda.mejores:
        ax.plot(
            [busqueda.q[0], X[i, 0]],
            [busqueda.q[1], X[i, 1]],
            "--", color="teal", alpha=0.6
        )
        ax.scatter(*X[i], c="teal", s=115,
                   edgecolors="black", zorder=5)

    # Consulta q
    ax.scatter(*busqueda.q, c="orange", s=150,
               edgecolors="black", zorder=6)
    ax.annotate("q", busqueda.q + [0.2, 0.2],
                fontsize=13, fontweight="bold")

    # Radio del peor candidato actual
    circulo = plt.Circle(
        busqueda.q, busqueda.radio,
        fill=False, edgecolor="orange",
        linestyle="--", alpha=0.65
    )
    ax.add_patch(circulo)

    # Comprobar vecinos exactos mediante Brute Force
    distancias = np.linalg.norm(X - busqueda.q, axis=1)
    exactos = set(np.argsort(distancias)[:busqueda.k])
    encontrados = {i for _, i in busqueda.mejores}
    recall = len(exactos & encontrados) / busqueda.k

    info = (
        f"{busqueda.mensaje}\n"
        f"Regiones exploradas: {busqueda.regiones} | "
        f"Distancias calculadas: {busqueda.calculos}/{len(X)}\n"
        f"Recall@{busqueda.k}: {recall:.2f} | "
        f"Radio actual: {busqueda.radio:.2f}"
    )

    ax.text(
        0.01, 1.02, info,
        transform=ax.transAxes,
        fontsize=9, va="bottom"
    )
    fig.canvas.draw_idle()

def reiniciar(event=None):
    global busqueda
    busqueda = NNSA(busqueda.q, int(slider_k.val))
    dibujar()

def siguiente(event):
    busqueda.paso()
    dibujar()

def ejecutar_todo(event):
    busqueda.ejecutar()
    dibujar()

def cambiar_k(valor):
    reiniciar()

def pulsar_grafica(event):
    global busqueda

    # Solo aceptar clics dentro de la gráfica
    if event.inaxes != ax:
        return

    if event.xdata is None or event.ydata is None:
        return

    q = np.array([event.xdata, event.ydata])
    busqueda = NNSA(q, int(slider_k.val))
    dibujar()

btn_paso.on_clicked(siguiente)
btn_todo.on_clicked(ejecutar_todo)
btn_reset.on_clicked(reiniciar)
slider_k.on_changed(cambiar_k)
fig.canvas.mpl_connect("button_press_event", pulsar_grafica)

dibujar()
plt.show()
