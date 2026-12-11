import numpy as np

from analise import (
    ajustar_modelos,
    decompor_svd,
    preparar_dados,
)
from graficos import (
    plotar_cotovelo_frobenius,
    plotar_pesos_ols_vs_pcr,
    plotar_retorno_acumulado,
    plotar_desvio_acumulado,
)


def main():
    k = 8
    dados = preparar_dados("data/precos_b3.csv")
    S, erro_frobenius, Vk = decompor_svd(dados["A_treino_cent"], k=k)
    x_ols, x_pcr, x_nnls = ajustar_modelos(dados, Vk)

    b_teste = dados["b_teste"]
    rmse_ols = np.sqrt(np.mean((b_teste - (dados["A_teste"] @ x_ols)) ** 2)) * 100
    rmse_pcr = np.sqrt(np.mean((b_teste - (dados["A_teste"] @ x_pcr)) ** 2)) * 100
    rmse_nnls = np.sqrt(np.mean((b_teste - (dados["A_teste"] @ x_nnls)) ** 2)) * 100

    print(f"Total de ações analisadas: {len(dados['tickers'])}")

    print("--- Erro Diário Fora da Amostra (RMSE 2025–2026) ---")
    print(f"OLS Direto : {rmse_ols:.4f}%")
    print(f"PCR (k={k})  : {rmse_pcr:.4f}%")
    print(f"NNLS (x>=0): {rmse_nnls:.4f}%\n")


    plotar_cotovelo_frobenius(S, erro_frobenius, k)
    plotar_pesos_ols_vs_pcr(dados["tickers"], x_ols, x_pcr, x_nnls, k)
    plotar_retorno_acumulado(dados["datas_teste"], dados["A_teste"], b_teste, x_ols, x_pcr, x_nnls, k)
    plotar_desvio_acumulado(dados["datas_teste"], dados["A_teste"], b_teste, x_ols, x_pcr, x_nnls, k)
    print("\nOs 4 gráficos foram salvos em PNG com sucesso.")


if __name__ == "__main__":
    main()
