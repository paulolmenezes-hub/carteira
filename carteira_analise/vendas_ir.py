"""Vendas de ações da B3 mês a mês e o limite de isenção de R$ 20 mil.

Na venda de ações no mercado à vista, o ganho é isento de IR quando o total
VENDIDO no mês (valor das vendas, não o lucro; somando todas as corretoras)
não passa de R$ 20.000. Acima disso, todo o ganho do mês é tributado (15% em
swing trade). FIIs, ETFs, BDRs e day trade não têm essa isenção.

Não faz I/O: recebe as operações por ativo (dicts data/tipo/quantidade/preco,
as mesmas da Visão geral) e o conjunto de ativos que entram na conta. Só vê as
vendas lançadas na planilha. Serve para acompanhar; não é apuração de imposto.
"""
from __future__ import annotations

import pandas as pd

LIMITE_ISENCAO_ACOES = 20_000.0


def vendas_de_acoes(ops_por_ativo: dict[str, list[dict]], elegiveis: set[str]) -> pd.DataFrame:
    """Uma venda por linha (ticker, data, quantidade, preco, valor, mes) dos
    ativos em ``elegiveis``, com a marca ``mesmo_dia`` quando houve compra do
    mesmo ativo no mesmo dia (possível day trade: o painel não sabe a hora)."""
    linhas = []
    for t, ops in ops_por_ativo.items():
        if t not in elegiveis:
            continue
        compras_dias = {pd.Timestamp(o["data"]).normalize() for o in ops if o["tipo"] == "compra"}
        for o in ops:
            if o["tipo"] != "venda" or o.get("preco") is None or pd.isna(o.get("preco")):
                continue
            d = pd.Timestamp(o["data"]).normalize()
            q, p = float(o["quantidade"]), float(o["preco"])
            linhas.append({"ticker": t, "data": d, "quantidade": q, "preco": p, "valor": q * p,
                           "mes": d.to_period("M"), "mesmo_dia": d in compras_dias})
    colunas = ["ticker", "data", "quantidade", "preco", "valor", "mes", "mesmo_dia"]
    return pd.DataFrame(linhas, columns=colunas).sort_values("data").reset_index(drop=True)


def resumo_mensal(vendas: pd.DataFrame, limite: float = LIMITE_ISENCAO_ACOES) -> pd.DataFrame:
    """Por mês com vendas: total vendido, quanto ainda cabia no limite, se
    passou, os ativos vendidos (ticker -> valor) e os de possível day trade."""
    colunas = ["mes", "total", "folga", "acima", "ativos", "mesmo_dia"]
    if vendas is None or vendas.empty:
        return pd.DataFrame(columns=colunas)
    linhas = []
    for mes, g in vendas.groupby("mes"):
        total = float(g["valor"].sum())
        ativos = g.groupby("ticker")["valor"].sum().sort_values(ascending=False).to_dict()
        linhas.append({"mes": mes, "total": total, "folga": max(limite - total, 0.0), "acima": total > limite,
                       "ativos": ativos, "mesmo_dia": sorted(set(g.loc[g["mesmo_dia"], "ticker"]))})
    return pd.DataFrame(linhas, columns=colunas).sort_values("mes", ascending=False).reset_index(drop=True)


def situacao_do_mes(resumo: pd.DataFrame, mes: pd.Period, limite: float = LIMITE_ISENCAO_ACOES) -> dict:
    """Total vendido no mês e quanto ainda cabe sem passar do limite."""
    linha = resumo[resumo["mes"] == mes] if resumo is not None and len(resumo) else None
    total = float(linha.iloc[0]["total"]) if linha is not None and len(linha) else 0.0
    return {"mes": mes, "total": total, "folga": max(limite - total, 0.0), "acima": total > limite,
            "uso": min(total / limite, 1.0) if limite else 0.0}
