import numpy as np
import pandas as pd


def preparar_dados(
    caminho_csv: str,
    data_corte: str = "2025-01-01",
    janela_treino: int = 75,
    janela_teste: int = 84,
) -> dict:
    precos = pd.read_csv(caminho_csv, index_col=0, parse_dates=True)

    # O log serve para colocar todas as ações na mesma escala (variação relativa diária)
    retornos = np.log(precos / precos.shift(1)).dropna()

    # Separando para montar o sistema matricial Ax = b
    b = retornos["^BVSP"]
    A = retornos.drop(columns=["^BVSP"])

    # Fatiamento na fonte: últimos pregões de treino e 1º quadrimestre B3 de teste
    A_treino = A.loc[:data_corte].iloc[-janela_treino:]
    b_treino = b.loc[:data_corte].iloc[-janela_treino:]

    A_teste = A.loc[data_corte:].iloc[:janela_teste]
    b_teste = b.loc[data_corte:].iloc[:janela_teste]

    # Centralizamos (subtraímos a média) em (0,0) para o SVD/PCA
    media_A = A_treino.mean()

    dados = {
        "tickers": A.columns.to_numpy(),
        "datas_teste": A_teste.index,
        "A_treino": A_treino.to_numpy(),
        "A_teste": A_teste.to_numpy(),
        "b_treino": b_treino.to_numpy(),
        "b_teste": b_teste.to_numpy(),
        "A_treino_cent": (A_treino - media_A).to_numpy(),
    }
    return dados


def decompor_svd(A_treino_cent: np.ndarray, k: int = 6):
    U, S, Vt = np.linalg.svd(A_treino_cent, full_matrices=False)

    norma_F_quad = np.sum(S ** 2)
    # Sabemos que esse erro nao pode ser negativo, mas usamos esse max(_,0) para evitar erros com ponto flutuante
    erro_quad = np.maximum(norma_F_quad - np.cumsum(S ** 2), 0.0) # Vetor de erros quadrados: erro_quad[0] = erro do PCA1
    erro_relativo_frobenius = np.sqrt(erro_quad / norma_F_quad)

    Vk = Vt[0:k].T # Reduzindo para o PCA de tamanho k
    return S, erro_relativo_frobenius, Vk


def resolver_nnls(A: np.ndarray, b: np.ndarray, max_iter: int = 30000, tol: float = 1e-11) -> np.ndarray:
    AtA = A.T @ A
    Atb = A.T @ b
    passo = 1.0 / np.linalg.eigvalsh(AtA)[-1]

    x = np.zeros(A.shape[1])
    for _ in range(max_iter):
        gradiente = AtA @ x - Atb
        x_novo = np.maximum(0.0, x - passo * gradiente)
        if np.linalg.norm(x_novo - x) < tol:
            break
        x = x_novo

    return x / np.sum(x)


def ajustar_modelos(dados: dict, Vk: np.ndarray):
    A = dados["A_treino"]
    b = dados["b_treino"]

    # 1. Mínimos Quadrados Comum com equações normais
    x_ols = np.linalg.solve(A.T @ A, A.T @ b)

    # 2. Mínimos Quadrados após a reducao (PCR)
    A_reduzida = A @ Vk
    # Resolvendo a eq. (Ax≈b): A_reduzida @ peso_fatores ≈ b
    pesos_fatores = np.linalg.solve(A_reduzida.T @ A_reduzida, A_reduzida.T @ b)
    x_pcr = Vk @ pesos_fatores
    x_pcr = x_pcr / np.sum(x_pcr)

    # 3. Mínimos Quadrados Não-Negativos
    x_nnls = resolver_nnls(A, b)

    return x_ols, x_pcr, x_nnls


if __name__ == "__main__":
    ...
