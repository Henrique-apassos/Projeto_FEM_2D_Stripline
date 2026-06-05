# Bibliotecas
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

def calculaMalha(a, b, alvo_elementos):
    """
    Calcula a discretização ideal aproximando-se do número de elementos solicitado,
    mantendo a proporção(aspect ratio) do domínio físico.
    """
    aspect_ratio = a / b

    # Calcula o número ideal de seguimentos em y
    Sy_ideal = math.sqrt(alvo_elementos / (2 * aspect_ratio))

    # Arredonda para o inteiro mais próximo
    Sy = int(round(Sy_ideal))

    # Para a aplicação ao Stirpline o sy tem que ser par
    Sy = Sy + 1 if Sy % 2 != 0 else Sy

    # Garantindo que teremos no mínimo 2 segmentos
    # (para formar 3 nós obrigatórios: chão, fita e teto)
    Sy = max(2, Sy)

    # Calcula os segmentos em x para manter a proporção
    Sx = max(1, int(round(Sy * aspect_ratio)))

    # Recalula os valores reais da malha gerada
    elementos_reais = 2 * Sx * Sy
    nx = Sx + 1 # número de nós em x
    ny = Sy + 1 # número de nós em y 
    total_nos = nx * ny

    print(f"Elementos gerados: {elementos_reais}; Nós em x: {nx}; Nós em y {ny}; Total de nós {total_nos};")

    return [elementos_reais, nx, ny]

def stripline_FEM_2d(a, b, W, Vo, eps_r, nElementos):

    # Calculando os parâmetros reais da malha
    [nElementos, nx, ny] = calculaMalha(a, b, nElementos)

    # Geração da malha (Grid estruturado)
    x = np.linspace(0, a, nx)
    y = np.linspace(0, b, ny)
    X, Y = np.meshgrid(x,y)
    nodes = np.vstack([X.ravel(), Y.ravel()]).T
    num_nodes = len(nodes)

    # Geração dos elementos (triângulos)
    triang = mtri.Triangulation(nodes[:, 0], nodes[:, 1])
    elementos = triang.triangles

    # Inicialização do Sistema Global
    K_global = lil_matrix((num_nodes, num_nodes))
    F_global = np.zeros(num_nodes)

    # Montagem da Matriz Global de Rigidez
    for el in elementos:
        # Índices dos nós locais (1, 2, 3)
        n1, n2, n3 = el

        # Coordenadas dos nós do elemento
        x1, y1 = nodes[n1]
        x2, y2 = nodes[n2]
        x3, y3 = nodes[n3]

        # Área do elemento (Ae)
        Ae = 0.5 * abs(((x2 - x1)*(y3 - y1)) -((x3 - x1) * (y2 - y1)))

       # Derivadas das funções de forma
        b1, c1 = y2 - y3, x3 - x2
        b2, c2 = y3 - y1, x1 - x3
        b3, c3 = y1 - y2, x2 - x1

        # Matriz gradiente B (2x3)
        B = np.array([[b1, b2, b3], 
                      [c1, c2, c3]])

        # Matriz de rigidez local do elemento (Ke)
        Ke = ((B.T @ B) / (4 * Ae)) * eps_r

        # Interseção das contribuições locais na matriz global
        for i in range(3):
            for j in range(3):
                K_global[el[i], el[j]] += Ke[i, j]

    # Aplicação das condições de contorno de Dirichlet
    tol = 1e-6 # Tolerância para a busca de coordenadas em ponto flutuante

    # Identificar nós nas bordas aterradas (V = 0)
    bound_nodes = np.where((nodes[:, 0] <= tol) | (nodes[:, 0] >= a - tol) |
                           (nodes[:, 1] <= tol) | (nodes[:, 1] >= b - tol))[0]

    # Fita Stripline (Vo)
    x_start = (a - W) / 2
    x_end = (a + W) / 2
    strip_nodes = np.where((np.abs(nodes[:, 1] - b/2) <= tol) &
                           (nodes[:, 0] >= x_start - tol) &
                           (nodes[:, 0] <= x_end + tol))[0]

    # Aplicação das condições de contorno na matriz
    for n in bound_nodes:
        K_global[n, :] = 0
        K_global[n, n] = 1.0
        F_global[n] = 0.0

    for n in strip_nodes:
        K_global[n, :] = 0
        K_global[n, n] = 1.0
        F_global[n] = Vo

    # Resolução do Sistema Linear
    # Converter para K_global para o formato CSR e usar o solver de forma eficiente
    K_csr = K_global.tocsr()
    V = spsolve(K_csr, F_global)

    # Pós-processamento e Visualização
    plt.figure(figsize=(10, 6))

    # Plotar o mapa de calor do potencial
    contour = plt.tricontourf(triang, V, levels=50, cmap='turbo')
    plt.colorbar(contour, label='Potencial Elétrico (V)')

    # Evidenciando a Fita Metálica
    plt.plot([x_start, x_end], [b/2, b/2], color='red', linewidth=4, label='Fita (1 V)')

    plt.title(f"Distribuição de Potencial na Stripline (MEF 2D) - {nElementos} elementos")
    plt.xlabel('Eixo x (mm)')
    plt.ylabel('Eixo y (mm)')
    plt.legend()
    plt.axis('equal')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Parâmetros
    a = 50 # Largura da caixa blindada (mm)
    b = 10 # Altura da caixa blindada (mm)
    W = 5 # Largura da fita stripline (mm)
    Vo = 1.0 # Potencial na fita (V)
    eps_r = 1.0 # Permissividade relativa (constante em todo o domínio)

    nElementos = 1e5 # Número de elementos da discretização (alvo)

    stripline_FEM_2d(a, b, W, Vo, eps_r, nElementos)