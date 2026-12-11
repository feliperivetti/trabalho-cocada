import matplotlib.pyplot as plt
import numpy as np


def plotar_cotovelo_frobenius(S: np.ndarray, erro_frobenius: np.ndarray, k: int, limite_postos: int = 30):
    eixo_x = np.arange(1, limite_postos + 1)
    erro_pct = erro_frobenius[:limite_postos] * 100

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    ax1.bar(eixo_x, S[:limite_postos], color="#3672D3")
    ax1.set_xlabel("Posto k (Número de Componentes)")
    ax1.set_ylabel(r"Informação Capturada ($\sqrt{\lambda}$)", color="#4C72B0")
    ax1.set_xticks(eixo_x)

    ax2 = ax1.twinx()
    ax2.plot(eixo_x, erro_pct, color="#C44E52", marker="o", linewidth=2)
    ax2.axvline(k, color="gray", linestyle="--", label=f"K escolhido (k={k})")
    ax2.set_ylabel("Erro Relativo Frobenius (%)", color="#C44E52")
    ax2.set_ylim(erro_pct.min() - 4, erro_pct.max() + 4)
    ax2.legend(loc="upper right")

    plt.title("Gráfico do Cotovelo do Erro e Autovalores")
    fig.tight_layout()
    plt.savefig("content/01_cotovelo_frobenius.png", dpi=300)
    plt.close()


def plotar_pesos_ols_vs_pcr(tickers: np.ndarray, x_ols: np.ndarray, x_pcr: np.ndarray, x_nnls: np.ndarray, k: int, top_n: int = 20):
    indices_top = np.argsort(np.abs(x_ols))[::-1][:top_n]
    x_pos = np.arange(len(indices_top))
    largura = 0.26

    plt.figure(figsize=(10, 4.5))
    plt.bar(x_pos - largura, x_ols[indices_top], width=largura, label="OLS Direto (Instável)", color="#C44E52")
    plt.bar(x_pos, x_pcr[indices_top], width=largura, label=f"PCR (k={k} fatores)", color="#55A868")
    plt.bar(x_pos + largura, x_nnls[indices_top], width=largura, label="NNLS (x ≥ 0)", color="#3672D3")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(x_pos, tickers[indices_top], rotation=45)
    plt.ylabel("Peso na Carteira")
    plt.title(f"Pesos Mínimos Quadrados vs PCR vs NNLS (Top {top_n} Ações)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("content/02_pesos_ols_vs_pcr.png", dpi=300)
    plt.close()


def plotar_retorno_acumulado(datas_teste, A_teste: np.ndarray, b_teste: np.ndarray,
                             x_ols: np.ndarray, x_pcr: np.ndarray, x_nnls: np.ndarray, k: int):
    ret_ibov = (np.exp(np.cumsum(b_teste)) - 1) * 100
    ret_ols = (np.exp(np.cumsum(A_teste @ x_ols)) - 1) * 100
    ret_pcr = (np.exp(np.cumsum(A_teste @ x_pcr)) - 1) * 100
    ret_nnls = (np.exp(np.cumsum(A_teste @ x_nnls)) - 1) * 100

    plt.figure(figsize=(10, 4.8))
    plt.plot(datas_teste, ret_ibov, label="Ibovespa Real", color="#00245E", linewidth=2.0)
    plt.plot(datas_teste, ret_nnls, label=f"Carteira NNLS ({np.sum(x_nnls > 1e-4)} ações)", color="#0062FF", linewidth=1.8)
    plt.plot(datas_teste, ret_pcr, label=f"Carteira PCR (k={k})", color="#0D9488", linestyle="--", linewidth=1.7)
    plt.plot(datas_teste, ret_ols, label="OLS Direto", color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)

    plt.ylabel("Retorno Acumulado (%)")
    plt.title("Validação Fora da Amostra: Replicação do Ibovespa")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig("content/03_retorno_acumulado_teste.png", dpi=300)
    plt.close()


def plotar_desvio_acumulado(datas_teste, A_teste: np.ndarray, b_teste: np.ndarray,
                            x_ols: np.ndarray, x_pcr: np.ndarray, x_nnls: np.ndarray, k: int):
    ret_ibov = (np.exp(np.cumsum(b_teste)) - 1) * 100
    desvio_nnls = (np.exp(np.cumsum(A_teste @ x_nnls)) - 1) * 100 - ret_ibov
    desvio_pcr = (np.exp(np.cumsum(A_teste @ x_pcr)) - 1) * 100 - ret_ibov
    desvio_ols = (np.exp(np.cumsum(A_teste @ x_ols)) - 1) * 100 - ret_ibov

    plt.figure(figsize=(10, 4.5))
    plt.axhline(0, color="#00245E", linewidth=1.8, label="Ibovespa Real (Referência 0%)")
    plt.plot(datas_teste, desvio_nnls, label=f"Carteira NNLS ({np.sum(x_nnls > 1e-4)} ações)",
             color="#0062FF", linewidth=1.8)
    plt.plot(datas_teste, desvio_pcr, label=f"Carteira PCR (k={k})",
             color="#0D9488", linestyle="--", linewidth=1.7)
    plt.plot(datas_teste, desvio_ols, label="OLS Direto",
             color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)

    plt.ylabel("Desvio vs. Ibovespa (p.p.)")
    plt.title("Desvio Acumulado em Relação ao Ibovespa")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig("content/04_desvio_acumulado_teste.png", dpi=300)
    plt.close()
