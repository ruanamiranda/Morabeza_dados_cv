"""Laboratório 8 (Sessão 12): segmentação dos clientes da Morabeza.

Calcula indicadores RFM por cliente (recência, frequência, valor), agrupa os clientes
com K-means e resume cada grupo para que a direção o consiga interpretar.
"""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAS = ["recencia", "frequencia", "valor", "ticket_medio"]
CATEGORICAS = ["tipo"]
SEMENTE = 42


def calcular_rfm(
    vendas: pd.DataFrame, clientes: pd.DataFrame, data_ref: str = "2026-01-01"
) -> pd.DataFrame:
    """Uma linha por cliente com compras: recencia (dias desde a última compra até data_ref),
    frequencia (número de compras), valor (faturação total), ticket_medio e tipo."""
    vendas = vendas.assign(total=vendas["quantidade"] * vendas["preco_unitario"])
    rfm = vendas.groupby("cliente_id").agg(
        ultima=("data", "max"),
        frequencia=("venda_id", "count"),
        valor=("total", "sum"),
    )
    rfm["recencia"] = (pd.Timestamp(data_ref) - rfm["ultima"]).dt.days
    rfm["ticket_medio"] = (rfm["valor"] / rfm["frequencia"]).round(1)
    rfm = rfm.join(clientes.set_index("cliente_id")[["tipo"]])
    return rfm[NUMERICAS + CATEGORICAS]


def criar_preprocessador() -> ColumnTransformer:
    """Normaliza as colunas numéricas e codifica o tipo de cliente em colunas 0/1."""
    return ColumnTransformer(
        [
            ("numericas", StandardScaler(), NUMERICAS),
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ]
    )


def avaliar_k(rfm: pd.DataFrame, ks=range(2, 9)) -> pd.DataFrame:
    """Para cada k, a inércia (método do cotovelo) e o coeficiente de silhueta."""
    X = criar_preprocessador().fit_transform(rfm)
    resultados = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE).fit(X)
        resultados.append(
            {"k": k, "inercia": km.inertia_, "silhueta": silhouette_score(X, km.labels_)}
        )
    return pd.DataFrame(resultados)


def segmentar(rfm: pd.DataFrame, k: int) -> pd.Series:
    """Rótulo de segmento (0 a k-1) para cada cliente, com um Pipeline pré-processamento + K-means."""
    modelo = Pipeline(
        [
            ("prep", criar_preprocessador()),
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=SEMENTE)),
        ]
    )
    return pd.Series(modelo.fit_predict(rfm), index=rfm.index, name="segmento")


def perfil_segmentos(rfm: pd.DataFrame, segmentos: pd.Series) -> pd.DataFrame:
    """Média das variáveis numéricas, número de clientes e % de HORECA em cada segmento."""
    dados = rfm.assign(segmento=segmentos, horeca=(rfm["tipo"] == "HORECA"))
    perfil = dados.groupby("segmento").agg(
        clientes=("recencia", "size"),
        recencia=("recencia", "mean"),
        frequencia=("frequencia", "mean"),
        valor=("valor", "mean"),
        ticket_medio=("ticket_medio", "mean"),
        pct_horeca=("horeca", "mean"),
    )
    perfil["pct_horeca"] = perfil["pct_horeca"] * 100
    return perfil.round(1)


# ---------------------------------------------------------------- Extensão (opcional)


def pca_2d(rfm: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
    """Coordenadas dos clientes nas 2 primeiras componentes principais e a variância explicada de cada uma."""
    X = criar_preprocessador().fit_transform(rfm)
    pca = PCA(n_components=2, random_state=SEMENTE)
    coords = pca.fit_transform(X)
    variancia = [round(float(v), 3) for v in pca.explained_variance_ratio_]
    return pd.DataFrame(coords, index=rfm.index, columns=["pc1", "pc2"]), variancia


def grafico_segmentos(coords: pd.DataFrame, segmentos: pd.Series, caminho: str) -> None:
    """Gráfico de dispersão dos clientes nas duas componentes, com uma cor por segmento, gravado em PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    for segmento in sorted(segmentos.unique()):
        pontos = coords[segmentos == segmento]
        ax.scatter(pontos["pc1"], pontos["pc2"], s=20, alpha=0.7, label=f"Segmento {segmento}")
    ax.set_xlabel("Componente principal 1")
    ax.set_ylabel("Componente principal 2")
    ax.set_title("Segmentos de clientes da Morabeza")
    ax.legend()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
