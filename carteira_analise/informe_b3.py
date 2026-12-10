"""Conferência dos proventos do painel com os arquivos da B3 (Área do
Investidor): o relatório consolidado anual (aba "Proventos Recebidos":
Produto, Tipo de Evento, Valor líquido) ou o extrato de proventos recebidos
(mesmas colunas e mais Pagamento e Quantidade), que serve para o ano em
andamento. Produtos que não são da bolsa (CRI, CDB, LCA, Tesouro) ficam de fora.

Não faz I/O: recebe as abas já lidas (``pd.read_excel(..., sheet_name=None)``)
e a tabela do ano do painel (``proventos_ir.resumo_por_ano``). O informe fica
só na sessão do navegador, como a planilha.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

TOLERANCIA_REAIS = 1.0     # diferença até R$ 1 ...
TOLERANCIA_RELATIVA = 0.01  # ... ou até 1% do valor conta como "bate"

# tipo de evento da B3 -> categoria do painel
_CATEGORIAS = {
    "dividendo": "dividendos",
    "juros sobre capital proprio": "jcp",
    "rendimento": "rendimentos",
    "amortizacao": "amortizacao",
    "restituicao de capital": "restituicao",
}


def _sem_acento(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", t).strip().lower()


def _numero(v) -> float | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = str(v).replace("R$", "").strip()
    if not t or t == "-":
        return None
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def ticker_base(produto: str) -> tuple[str, bool]:
    """Código de negociação sem o recibo de subscrição: "CPTS11B" -> ("CPTS11", True);
    "HGCR13" -> ("HGCR11", True)."""
    p = str(produto).strip().upper().split(" ")[0]
    if re.fullmatch(r"[A-Z][A-Z0-9]{3}\d{1,2}B", p):
        return p[:-1], True
    if re.fullmatch(r"[A-Z][A-Z0-9]{3}1[2-5]", p):  # recibo de subscrição de FII (HGCR13, MXRF14) -> o fundo
        return p[:4] + "11", True
    return p, False


def ano_do_nome(nome_arquivo: str | None) -> int | None:
    """Ano no nome do arquivo da B3 ("relatorio-consolidado-anual-2025.xlsx")."""
    m = re.search(r"(20\d{2})", str(nome_arquivo or ""))
    return int(m.group(1)) if m else None


_CODIGO_BOLSA = re.compile(r"[A-Z][A-Z0-9]{3}\d{1,2}B?")


def ler_proventos_informe(abas: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """Aba de proventos do informe -> DataFrame (produto, ticker, recibo,
    categoria, evento, valor, pagamento). ``pagamento`` só vem no extrato de
    proventos recebidos (NaT no consolidado). None se o arquivo não tiver
    essa aba."""
    aba = next((df for nome, df in abas.items()
                if "provento" in _sem_acento(nome) and "receber" not in _sem_acento(nome)), None)
    if aba is None or aba.empty:
        return None
    colunas = {_sem_acento(c): c for c in aba.columns}
    if any(k.startswith("previsao") for k in colunas):
        return None  # extrato de proventos a receber (ver ler_proventos_a_receber)
    c_prod = next((colunas[k] for k in colunas if k.startswith("produto")), None)
    c_tipo = next((colunas[k] for k in colunas if "tipo" in k and "evento" in k), None)
    c_valor = next((colunas[k] for k in colunas if "valor liquido" in k), None)
    c_pag = next((colunas[k] for k in colunas if k.startswith("pagamento")), None)
    if not (c_prod and c_tipo and c_valor):
        return None
    linhas = []
    for _, r in aba.iterrows():
        produto, evento, valor = r[c_prod], r[c_tipo], _numero(r[c_valor])
        if pd.isna(produto) or pd.isna(evento) or valor is None:
            continue  # linhas de total e em branco
        codigo = str(produto).strip().upper().split(" ")[0]
        if not _CODIGO_BOLSA.fullmatch(codigo):
            continue  # renda fixa e Tesouro: fora da conferência
        ticker, recibo = ticker_base(produto)
        pag = pd.to_datetime(r[c_pag], dayfirst=True, errors="coerce") if c_pag else pd.NaT
        linhas.append({"produto": str(produto).strip().split(" ")[0], "ticker": ticker, "recibo": recibo,
                       "categoria": _CATEGORIAS.get(_sem_acento(evento), "outro"),
                       "evento": str(evento).strip(), "valor": valor, "pagamento": pag})
    return pd.DataFrame(linhas, columns=["produto", "ticker", "recibo", "categoria", "evento", "valor", "pagamento"])


def juntar_extratos_recebidos(informes: list[pd.DataFrame]) -> pd.DataFrame:
    """Junta extratos de proventos recebidos (de períodos que podem se
    sobrepor) sem contar um pagamento em dobro: a mesma linha (produto,
    evento, data e valor) que aparece em mais de um arquivo conta uma vez;
    repetida dentro de um mesmo arquivo, conta quantas vezes aparece nele."""
    vistos: dict[tuple, int] = {}
    partes = []
    for inf in informes:
        if inf is None or inf.empty:
            continue
        chave = list(zip(inf["produto"], inf["evento"], pd.to_datetime(inf["pagamento"]), inf["valor"].round(2)))
        contagem: dict[tuple, int] = {}
        manter = []
        for k in chave:
            contagem[k] = contagem.get(k, 0) + 1
            manter.append(contagem[k] > vistos.get(k, 0))
        for k, n in contagem.items():
            vistos[k] = max(vistos.get(k, 0), n)
        partes.append(inf[manter])
    if not partes:
        return pd.DataFrame(columns=["produto", "ticker", "recibo", "categoria", "evento", "valor", "pagamento"])
    return (pd.concat(partes, ignore_index=True).sort_values("pagamento", kind="stable").reset_index(drop=True))


def meses_sem_pagamento(informe: pd.DataFrame) -> list[pd.Period]:
    """Meses entre o primeiro e o último pagamento do extrato sem nenhum
    pagamento: provavelmente falta o extrato desse período."""
    d = pd.to_datetime(informe["pagamento"]).dropna() if informe is not None and len(informe) else None
    if d is None or d.empty:
        return []
    com = set(d.dt.to_period("M"))
    return [m for m in pd.period_range(d.min(), d.max(), freq="M") if m not in com]


def ler_proventos_a_receber(abas: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """Extrato de proventos a receber da B3 (Extratos → Proventos → A receber)
    -> DataFrame (ticker, categoria, evento, pagamento, quantidade, valor),
    uma linha por linha do arquivo; ``valor`` é o líquido (no JCP, já sem o
    IR). Só produtos da bolsa. None se o arquivo não for esse extrato."""
    for nome, aba in abas.items():
        if aba is None or aba.empty:
            continue
        colunas = {_sem_acento(c): c for c in aba.columns}
        c_prev = next((colunas[k] for k in colunas if k.startswith("previsao")), None)
        if c_prev is None and "receber" not in _sem_acento(nome):
            continue
        c_prod = next((colunas[k] for k in colunas if k.startswith("produto")), None)
        c_tipo = next((colunas[k] for k in colunas if "tipo" in k and "evento" in k), None)
        c_valor = next((colunas[k] for k in colunas if "valor liquido" in k), None)
        c_qtd = next((colunas[k] for k in colunas if k.startswith("quantidade")), None)
        if not (c_prod and c_tipo and c_valor and c_prev):
            continue
        linhas = []
        for _, r in aba.iterrows():
            produto, evento, valor = r[c_prod], r[c_tipo], _numero(r[c_valor])
            if pd.isna(produto) or pd.isna(evento) or valor is None:
                continue
            codigo = str(produto).strip().upper().split(" ")[0]
            if not _CODIGO_BOLSA.fullmatch(codigo):
                continue
            ticker, _ = ticker_base(produto)
            linhas.append({"ticker": ticker, "categoria": _CATEGORIAS.get(_sem_acento(evento), "outro"),
                           "evento": str(evento).strip(),
                           "pagamento": pd.to_datetime(r[c_prev], dayfirst=True, errors="coerce"),
                           "quantidade": _numero(r[c_qtd]) if c_qtd else None, "valor": valor})
        return pd.DataFrame(linhas, columns=["ticker", "categoria", "evento", "pagamento", "quantidade", "valor"])
    return None


def resumo_a_receber(a_receber: pd.DataFrame) -> pd.DataFrame:
    """Soma as linhas iguais (mesmo ativo, tipo e data de pagamento) do
    extrato de proventos a receber; ordenado pela data."""
    if a_receber is None or a_receber.empty:
        return pd.DataFrame(columns=["ticker", "categoria", "evento", "pagamento", "valor"])
    return (a_receber.groupby(["pagamento", "ticker", "categoria", "evento"], as_index=False, dropna=False)["valor"]
            .sum().sort_values(["pagamento", "ticker"], kind="stable").reset_index(drop=True)
            [["ticker", "categoria", "evento", "pagamento", "valor"]])


def periodo_do_informe(informe: pd.DataFrame) -> tuple[int, pd.Timestamp, pd.Timestamp] | None:
    """(ano, primeira, última data de pagamento) do extrato de proventos
    recebidos; None no consolidado anual (sem datas) ou se as datas cobrirem
    mais de um ano."""
    if informe is None or "pagamento" not in informe or informe["pagamento"].isna().all():
        return None
    d = pd.to_datetime(informe["pagamento"]).dropna()
    if d.dt.year.nunique() != 1:
        return None
    return int(d.dt.year.iloc[0]), d.min(), d.max()


def _bate(painel: float, b3: float) -> bool:
    return abs(painel - b3) <= max(TOLERANCIA_REAIS, TOLERANCIA_RELATIVA * max(abs(b3), abs(painel)))


def conciliar(informe: pd.DataFrame, tabela_painel: pd.DataFrame, tickers_planilha: set[str],
              fiis: set[str], sem_dados: set[str] | None = None, sem_data: set[str] | None = None) -> pd.DataFrame:
    """Uma linha por ativo e categoria (dividendos, JCP líquido, rendimentos,
    amortização) com o valor do informe, o do painel, a diferença e o
    diagnóstico. ``tabela_painel``: ``resumo_por_ano`` (tickers com ou sem
    .SA); ``tickers_planilha`` e ``fiis``: códigos sem .SA. ``sem_dados``:
    ativos sem resposta do Fundamentus; ``sem_data``: ativos com provento sem
    data de pagamento no Fundamentus (o que faltar no painel vem daí)."""
    sem_dados, sem_data = sem_dados or set(), sem_data or set()
    painel = {}
    if tabela_painel is not None and len(tabela_painel):
        for _, r in tabela_painel.iterrows():
            t = str(r["ticker"]).replace(".SA", "")
            painel[t] = {"dividendos": float(r["dividendos"]), "jcp": float(r["jcp_liquido"]),
                         "rendimentos": float(r["rendimentos"]), "amortizacao": float(r["amortizacao"])}
    b3: dict[str, dict[str, float]] = {}
    recibos: dict[str, list[str]] = {}
    extras: list[dict] = []
    for r in informe.itertuples():
        t = r.ticker
        if r.recibo:
            recibos.setdefault(t, []).append(r.produto)
        if r.categoria == "rendimentos" and t not in fiis and not re.fullmatch(r"[A-Z][A-Z0-9]{3}11", t):
            extras.append({"ticker": t, "categoria": "atualizacao", "b3": r.valor})  # ação: atualização monetária
            continue
        if r.categoria in ("restituicao", "outro"):
            extras.append({"ticker": t, "categoria": r.categoria, "b3": r.valor, "evento": r.evento})
            continue
        b3.setdefault(t, {}).setdefault(r.categoria, 0.0)
        b3[t][r.categoria] += r.valor
    linhas = []
    for t in sorted(set(b3) | set(painel)):
        for cat in ("dividendos", "jcp", "rendimentos", "amortizacao"):
            v_b3 = b3.get(t, {}).get(cat, 0.0)
            v_p = painel.get(t, {}).get(cat, 0.0)
            if abs(v_b3) < 0.005 and abs(v_p) < 0.005:
                continue
            if t not in tickers_planilha:
                diag, sit = "não está na planilha", "fora"
            elif t not in b3:
                diag, sit = "não aparece no informe: outra corretora ou conta?", "diferente"
            elif _bate(v_p, v_b3):
                diag, sit = "bate", "ok"
            elif v_p < v_b3 and t in sem_dados:
                diag, sit = "o Fundamentus não respondeu para este ativo: vale o valor da B3", "diferente"
            elif v_p < v_b3 and t in sem_data:
                diag, sit = ("o Fundamentus não tem a data de pagamento de provento deste ativo: vale o valor da B3",
                             "diferente")
            elif v_p < v_b3:
                diag, sit = "faltou no painel: compras antigas não lançadas ou quantidade na data-com", "diferente"
            else:
                diag, sit = "a mais no painel: vendas não lançadas ou quantidade na data-com", "diferente"
            if t in recibos and cat == "rendimentos":
                diag += f" (informe inclui o recibo {', '.join(sorted(set(recibos[t])))})"
            linhas.append({"ticker": t, "categoria": cat, "b3": v_b3, "painel": v_p, "diferenca": v_p - v_b3,
                           "situacao": sit, "diagnostico": diag})
    for e in extras:
        diag = {"atualizacao": "atualização de provento pago com atraso (fora do Fundamentus)",
                "restituicao": "não é renda: reduz o custo da ação. Lance na aba Operações como Restituição de capital (quantidade de ações e valor por ação)"}.get(
            e["categoria"], f"{e.get('evento', 'outro evento')}: confira no informe")
        linhas.append({"ticker": e["ticker"], "categoria": e["categoria"], "b3": e["b3"], "painel": 0.0,
                       "diferenca": -e["b3"], "situacao": "informativo", "diagnostico": diag})
    return pd.DataFrame(linhas, columns=["ticker", "categoria", "b3", "painel", "diferenca", "situacao",
                                         "diagnostico"])


def resumo_conciliacao(c: pd.DataFrame) -> dict:
    """Totais por categoria (informe × painel) e contagem por situação."""
    tot = {}
    for cat in ("dividendos", "jcp", "rendimentos", "amortizacao"):
        parte = c[c["categoria"] == cat]
        if len(parte):
            na = parte[parte["situacao"] != "fora"]
            tot[cat] = {"b3": float(parte["b3"].sum()), "painel": float(parte["painel"].sum()),
                        "b3_planilha": float(na["b3"].sum())}
    return {"totais": tot, "contagem": c["situacao"].value_counts().to_dict()}


# ---------------------------------------------------------------------------
# Posição em 31/12: abas "Posição - Ações / ETF / Fundos" do consolidado anual
# ---------------------------------------------------------------------------

_CLASSE_POSICAO = {"acoes": "Ação", "etf": "ETF", "fundos": "FII", "bdr": "BDR"}
JANELA_LIQUIDACAO_DIAS = 7  # negócios nos últimos dias do ano podem liquidar só em janeiro (D+2)


def ler_posicao_consolidado(abas: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """Abas "Posição - ..." da bolsa (com "Código de Negociação") ->
    DataFrame (ticker, classe, quantidade), uma linha por código, somando
    contas e corretoras. Recibo de subscrição de FII vai para o código do
    fundo (como na planilha); fracionário (final F), para o código cheio.
    Renda fixa e Tesouro ficam de fora. None se não houver essas abas."""
    total: dict[str, float] = {}
    classe: dict[str, str] = {}
    achou = False
    for nome, df in abas.items():
        n = _sem_acento(nome)
        if not n.startswith("posicao") or df is None or df.empty:
            continue
        colunas = {_sem_acento(c): c for c in df.columns}
        c_cod = next((colunas[k] for k in colunas if "codigo de negociacao" in k), None)
        c_qtd = colunas.get("quantidade")
        if c_cod is None or c_qtd is None:
            continue
        achou = True
        rotulo = next((v for k, v in _CLASSE_POSICAO.items() if k in n), "Outro")
        for cod, q in zip(df[c_cod], df[c_qtd]):
            cod = str(cod).strip().upper()
            q = _numero(q)
            if not _CODIGO_BOLSA.fullmatch(re.sub(r"F$", "", cod)) or q is None:
                continue
            t, _ = ticker_base(re.sub(r"^([A-Z][A-Z0-9]{3}\d{1,2})F$", r"\1", cod))
            total[t] = total.get(t, 0.0) + q
            classe.setdefault(t, rotulo)
    if not achou:
        return None
    return pd.DataFrame([{"ticker": t, "classe": classe[t], "quantidade": q} for t, q in sorted(total.items())],
                        columns=["ticker", "classe", "quantidade"])


def _quantidade_ate(ops: list[dict], data, sem_negocios_depois=None) -> float:
    """Quantidade ao fim de ``data``. Com ``sem_negocios_depois``, compras e
    vendas depois dessa data não contam (ainda não liquidadas); eventos sim."""
    q = 0.0
    for op in ops:
        d = pd.Timestamp(op["data"])
        if d > pd.Timestamp(data):
            continue
        tipo = op["tipo"]
        if sem_negocios_depois is not None and tipo in ("compra", "venda") and d > pd.Timestamp(sem_negocios_depois):
            continue
        if tipo in ("venda", "grupamento"):
            q -= float(op["quantidade"])
        else:  # compra, bonificação, desdobramento (restituição tem quantidade 0)
            q += float(op["quantidade"])
    return q


def _dica_posicao(planilha: float, b3: float) -> str:
    if planilha <= 1e-9:
        return "não está na planilha nessa data: compra ou ativo não lançado?"
    if b3 <= 1e-9:
        return "não aparece na B3 em 31/12: venda não lançada?"
    r = b3 / planilha
    if r >= 1.5 and abs(r - round(r)) < 0.02:
        return f"B3 tem {round(r):g} vezes a planilha: desdobramento não lançado?"
    if r <= 1 / 1.5 and abs(1 / r - round(1 / r)) < 0.02:
        return f"planilha tem {round(1 / r):g} vezes a B3: grupamento não lançado?"
    if r > 1:
        return "B3 tem mais: compra, subscrição ou bonificação não lançada?"
    return "planilha tem mais: venda não lançada ou compra a mais?"


def conferir_posicao(posicao_b3: pd.DataFrame, ops_por_ticker: dict[str, list[dict]], ano: int) -> pd.DataFrame:
    """Quantidade de cada ativo da B3 em 31/12/``ano``: planilha × B3.
    ``ops_por_ticker``: operações da planilha (``operacoes_do_ticker``),
    chaves com ou sem .SA (ativos dos EUA ficam de fora).

    Situações: "ok" (bate; também quando a diferença é um negócio dos últimos
    dias do ano, que liquida só em janeiro — D+2); "diferente" (com uma dica
    do que pode ser); "fora" (o ativo não está na planilha, ou a planilha só
    começa a acompanhá-lo depois dessa data: não é erro). Um código que só
    aparece na planilha e outro só na B3, com a mesma quantidade, é tratado
    como troca de código (ex.: MBLY3 -> TOKY3). Colunas: ticker, classe,
    planilha, b3, diferenca, situacao, dica."""
    fim = pd.Timestamp(ano, 12, 31)
    corte = fim - pd.Timedelta(days=JANELA_LIQUIDACAO_DIAS)
    planilha, liquidada, inicio = {}, {}, {}
    for t, ops in ops_por_ticker.items():
        base = str(t).upper().removesuffix(".SA")
        if not _CODIGO_BOLSA.fullmatch(base) or not ops:
            continue
        planilha[base] = _quantidade_ate(ops, fim)
        liquidada[base] = _quantidade_ate(ops, fim, sem_negocios_depois=corte)
        inicio[base] = min(pd.Timestamp(o["data"]) for o in ops)
    b3 = dict(zip(posicao_b3["ticker"], posicao_b3["quantidade"])) if posicao_b3 is not None else {}
    classes = dict(zip(posicao_b3["ticker"], posicao_b3["classe"])) if posicao_b3 is not None else {}
    linhas = []
    for t in sorted(set(b3) | {k for k, q in planilha.items() if abs(q) > 1e-6}):
        q_b3, q_p = float(b3.get(t, 0.0)), float(planilha.get(t, 0.0))
        if abs(q_b3 - q_p) <= 1e-6:
            sit, dica = "ok", "bate"
        elif abs(q_b3 - liquidada.get(t, q_p)) <= 1e-6:
            sit, dica = "ok", "bate: negócio do fim do ano liquidou só em janeiro (D+2)"
        elif t not in planilha:
            sit, dica = "fora", "ativo não está na planilha"
        elif abs(q_p) <= 1e-6 and inicio[t] > fim:
            sit, dica = "fora", f"a planilha começa este ativo em {inicio[t]:%d/%m/%Y}"
        else:
            sit, dica = "diferente", _dica_posicao(q_p, q_b3)
        linhas.append({"ticker": t, "classe": classes.get(t, "—"), "planilha": q_p, "b3": q_b3,
                       "diferenca": q_p - q_b3, "situacao": sit, "dica": dica})
    # troca de código: só na planilha × só na B3, mesma quantidade
    so_planilha = [l for l in linhas if l["situacao"] != "ok" and l["b3"] == 0 and l["planilha"] > 0]
    so_b3 = [l for l in linhas if l["situacao"] != "ok" and l["planilha"] == 0 and l["b3"] > 0]
    for lp in so_planilha:
        par = next((lb for lb in so_b3 if abs(lb["b3"] - lp["planilha"]) <= 1e-6), None)
        if par is not None:
            so_b3.remove(par)
            lp.update(situacao="ok", dica=f"bate com {par['ticker']} na B3: mesmo ativo com código novo")
            par.update(situacao="ok", dica=f"bate com {lp['ticker']} na planilha: mesmo ativo com código novo")
    return pd.DataFrame(linhas, columns=["ticker", "classe", "planilha", "b3", "diferenca", "situacao", "dica"])
