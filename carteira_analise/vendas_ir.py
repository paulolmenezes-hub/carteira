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


# ---------------------------------------------------------------------------
# Apuração mensal do ganho e do imposto (estimativa), com prejuízo a compensar
# ---------------------------------------------------------------------------
ALIQUOTA_COMUM = 0.15  # ações e ETFs, operações comuns
ALIQUOTA_FII = 0.20


def resultados_das_vendas(ops_por_ativo: dict[str, list[dict]], grupos: dict[str, str]) -> pd.DataFrame:
    """Ganho ou perda de cada venda pelo preço médio de compra (custo médio,
    como manda a Receita). ``grupos``: ticker -> "acao", "etf" ou "fii" (os
    demais ativos ficam de fora). Eventos (desdobramento, grupamento,
    bonificação) entram pela mesma regra da planilha. Colunas: ticker, grupo,
    data, mes, valor_venda, custo, resultado, mesmo_dia."""
    from .planilha import aplicar_eventos_societarios
    linhas = []
    for t, ops in ops_por_ativo.items():
        g = grupos.get(t)
        if g is None:
            continue
        try:
            padrao = aplicar_eventos_societarios(ops)
        except ValueError:
            continue
        compras_dias = {pd.Timestamp(o["data"]).normalize() for o in padrao if o["tipo"] == "compra"
                        and not o.get("evento")}
        q, custo = 0.0, 0.0
        for o in padrao:
            qo, p = float(o["quantidade"]), float(o.get("preco") or 0.0)
            if o["tipo"] == "restituicao":  # capital devolvido: reduz o custo, não é venda
                custo = max(custo - float(o.get("valor", 0.0)), 0.0)
                continue
            if o["tipo"] == "compra":
                q += qo
                custo += qo * p
                continue
            pm = custo / q if q > 1e-9 else 0.0
            vendida = min(qo, q) if q > 1e-9 else qo
            d = pd.Timestamp(o["data"]).normalize()
            linhas.append({"ticker": t, "grupo": g, "data": d, "mes": d.to_period("M"), "valor_venda": qo * p,
                           "custo": vendida * pm, "resultado": qo * p - vendida * pm, "mesmo_dia": d in compras_dias})
            custo -= vendida * pm
            q -= vendida
            if q <= 1e-9:
                q, custo = 0.0, 0.0
    colunas = ["ticker", "grupo", "data", "mes", "valor_venda", "custo", "resultado", "mesmo_dia"]
    return pd.DataFrame(linhas, columns=colunas).sort_values("data").reset_index(drop=True)


def apuracao_mensal(resultados: pd.DataFrame, ano: int, prejuizo_acoes: float = 0.0, prejuizo_fii: float = 0.0,
                    limite: float = LIMITE_ISENCAO_ACOES) -> pd.DataFrame:
    """Mês a mês do ano, como na ficha de Renda Variável do IRPF.

    Operações comuns (ações e ETFs): o ganho com ações é isento no mês em
    que o total vendido de ações não passa de ``limite``; o de ETFs nunca é.
    Perdas sempre entram no prejuízo a compensar (mesmo em mês isento).
    Base = resultado tributável − prejuízo acumulado; imposto 15%.
    FIIs: sem isenção, prejuízo próprio, imposto 20%. ``prejuizo_*``: saldo a
    compensar em 31/12 do ano anterior (da declaração)."""
    r = resultados[resultados["data"].dt.year == ano] if resultados is not None and len(resultados) else None
    linhas = []
    acum_c, acum_f = float(prejuizo_acoes or 0.0), float(prejuizo_fii or 0.0)
    for m in range(1, 13):
        mes = pd.Period(year=ano, month=m, freq="M")
        g = r[r["mes"] == mes] if r is not None else pd.DataFrame(columns=resultados.columns)
        acoes, etfs, fiis = (g[g["grupo"] == x] for x in ("acao", "etf", "fii"))
        vendas_acoes = float(acoes["valor_venda"].sum())
        res_acoes, res_etf, res_fii = (float(x["resultado"].sum()) for x in (acoes, etfs, fiis))
        isento = vendas_acoes <= limite and res_acoes > 0
        tributavel = (0.0 if isento else res_acoes) + res_etf
        anterior_c = acum_c
        if tributavel >= 0:
            usado_c = min(acum_c, tributavel)
            base_c = tributavel - usado_c
            acum_c -= usado_c
        else:
            usado_c, base_c = 0.0, 0.0
            acum_c += -tributavel
        anterior_f = acum_f
        if res_fii >= 0:
            usado_f = min(acum_f, res_fii)
            base_f = res_fii - usado_f
            acum_f -= usado_f
        else:
            usado_f, base_f = 0.0, 0.0
            acum_f += -res_fii
        linhas.append({
            "mes": mes, "vendas_acoes": vendas_acoes, "resultado_acoes": res_acoes, "resultado_etf": res_etf,
            "isento": isento, "acima_limite": vendas_acoes > limite,
            "prejuizo_anterior": anterior_c, "base": base_c, "prejuizo_final": acum_c,
            "imposto": base_c * ALIQUOTA_COMUM,
            "vendas_fii": float(fiis["valor_venda"].sum()), "resultado_fii": res_fii,
            "prejuizo_fii_anterior": anterior_f, "base_fii": base_f, "prejuizo_fii_final": acum_f,
            "imposto_fii": base_f * ALIQUOTA_FII,
            "mesmo_dia": sorted(set(g.loc[g["mesmo_dia"], "ticker"])) if len(g) else [],
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Aba "IR" da planilha (opcional): prejuízo a compensar em 31/12 de cada ano
# ---------------------------------------------------------------------------
NOMES_ABA_IR = ["IR", "Prejuízos", "Prejuizos", "Prejuízo a compensar", "Prejuizo a compensar"]


def ler_prejuizos(df: pd.DataFrame | None) -> dict[int, dict[str, float]]:
    """Aba IR -> {ano: {"acoes": valor, "fii": valor}}, com o prejuízo a
    compensar em 31/12 daquele ano (da declaração). Colunas reconhecidas: Ano;
    uma com "aç"/"ac" (ações, mercado à vista) e uma com "fii". Linhas sem ano
    ficam de fora; valor em branco vale 0."""
    import unicodedata
    from .planilha import ler_numero
    if df is None or df.empty:
        return {}
    norm = lambda c: unicodedata.normalize("NFKD", str(c)).encode("ascii", "ignore").decode().lower()
    cols = {norm(c): c for c in df.columns}
    c_ano = next((cols[k] for k in cols if k.strip().startswith("ano")), None)
    c_fii = next((cols[k] for k in cols if "fii" in k), None)
    c_acoes = next((cols[k] for k in cols if "aco" in k or "acao" in k), None)
    if c_ano is None or (c_fii is None and c_acoes is None):
        return {}
    def num(v):
        try:
            x = ler_numero(v)
        except (ValueError, TypeError):
            return None
        return None if pd.isna(x) else float(x)
    saida = {}
    for _, r in df.iterrows():
        ano = num(r[c_ano])
        if ano is None or not 1990 <= ano <= 2100:
            continue
        saida[int(ano)] = {"acoes": abs(num(r[c_acoes]) or 0.0) if c_acoes is not None else 0.0,
                           "fii": abs(num(r[c_fii]) or 0.0) if c_fii is not None else 0.0}
    return saida
