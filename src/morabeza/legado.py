"""Código antigo que alguém deixou no projeto, já limpo com o ruff."""


def margem(preco_venda, preco_custo):
    if preco_venda == 0:
        return 0
    return (preco_venda - preco_custo) / preco_venda
