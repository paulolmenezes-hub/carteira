"""Operações a partir dos extratos da B3 (Área do Investidor) e junção com a
planilha do usuário.

- Extrato de **negociação**: compras e vendas (mercado à vista e
  fracionário), somadas por ativo, dia e tipo, ao preço médio do dia.
- Extrato de **movimentação**: eventos que mudam a posição — desdobro,
  grupamento (a B3 informa a quantidade nova; vira a diferença), bonificação
  em ativos (sem custo atribuído: fica marcada), leilão de fração (venda),
  direitos de subscrição exercidos (compra, sem preço: fica marcada) e
  restituição de capital. Incorporação, cisão e restituição de capital em
  ações viram aviso, para lançar à mão.

``juntar_com_planilha``: a planilha prevalece. Do extrato entra só o que não
casa com nenhuma linha dela (mesmo ativo e tipo; data da planilha de 0 a 6
dias depois da B3; a quantidade de uma linha ou a soma de até 3 do mesmo
dia). Diferenças de quantidade e preço são avisadas, nunca corrigidas.

Não faz I/O: recebe as abas já lidas (``pd.read_excel(..., sheet_name=None)``).
Os extratos ficam só na sessão do navegador, como a planilha.
"""
from __future__ import annotations

import itertools
import re
import unicodedata
from collections import Counter

import pandas as pd

from .informe_b3 import ticker_base
from .planilha import normalizar_ticker, normalizar_tipo_operacao

JANELA_DIAS = 6            # data da planilha até 6 dias depois da data da B3
JANELA_SUBSCRICAO_DIAS = 90  # subscrição: lançada na data do exercício ou na chegada das cotas
TOLERANCIA_PRECO = 0.01    # diferença de preço até 1% não é avisada (custos lançados no preço)

COLUNAS = ["ticker", "tipo", "quantidade", "preco", "data", "tipo_ativo", "origem", "atencao"]


def _sem_acento(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", t).strip().lower()


def _num(v) -> float | None:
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


def _data(v) -> pd.Timestamp | None:
    d = pd.to_datetime(v, dayfirst=True, errors="coerce")
    return None if pd.isna(d) else pd.Timestamp(d).normalize()


def codigo_do_ativo(produto) -> tuple[str | None, str]:
    """Código de negociação -> (código do ativo, papel do código):
    "VALE3F" -> ("VALE3", "ativo"); "HGCR13" -> ("HGCR11", "recibo");
    "TGAR12" -> ("TGAR11", "direito"); "ABCB2" -> ("ABCB4", "direito");
    "RRRP9" -> ("RRRP3", "recibo"). ``produto`` pode vir como
    "VALE3 - VALE S.A."."""
    p = str(produto).strip().upper().split(" ")[0]
    p = re.sub(r"^([A-Z][A-Z0-9]{3}\d{1,2})F$", r"\1", p)
    if not re.fullmatch(r"[A-Z][A-Z0-9]{3}\d{1,2}B?", p):
        return None, ""
    if re.fullmatch(r"[A-Z][A-Z0-9]{3}12", p):
        return p[:4] + "11", "direito"
    if re.fullmatch(r"[A-Z][A-Z0-9]{3}1[3-5]", p):
        return p[:4] + "11", "recibo"
    m = re.fullmatch(r"([A-Z][A-Z0-9]{3})(1|2|9|10)", p)
    if m:  # ações: 1/2 = direito ON/PN, 9/10 = recibo ON/PN
        base = m.group(1) + ("3" if m.group(2) in ("1", "9") else "4")
        return base, "direito" if m.group(2) in ("1", "2") else "recibo"
    t, recibo = ticker_base(p)
    return t, "recibo" if recibo else "ativo"


# ---------------------------------------------------------------------------
# Leitura
# ---------------------------------------------------------------------------

def identificar_extrato(abas: dict[str, pd.DataFrame]) -> tuple[str | None, pd.DataFrame | None]:
    """("negociacao" | "movimentacao", DataFrame) ou (None, None)."""
    for df in abas.values():
        if df is None or df.empty:
            continue
        cols = {_sem_acento(c) for c in df.columns}
        if {"data do negocio", "tipo de movimentacao", "codigo de negociacao"} <= cols:
            return "negociacao", df
        if {"entrada/saida", "movimentacao", "produto"} <= cols:
            return "movimentacao", df
    return None, None


def _juntar_sem_repetir(partes: list[pd.DataFrame]) -> pd.DataFrame:
    """Extratos de períodos que se sobrepõem: cada linha idêntica conta o
    máximo de vezes em que aparece num mesmo arquivo (dois negócios iguais no
    mesmo dia continuam dois; a mesma linha em dois arquivos conta uma vez)."""
    if not partes:
        return pd.DataFrame()
    colunas = list(partes[0].columns)
    maximo: Counter = Counter()
    exemplo = {}
    for df in partes:
        df = df.reindex(columns=colunas)
        cont = Counter()
        for linha in df.itertuples(index=False):
            chave = tuple("" if (isinstance(v, float) and pd.isna(v)) else str(v) for v in linha)
            cont[chave] += 1
            exemplo.setdefault(chave, tuple(linha))
        for k, n in cont.items():
            maximo[k] = max(maximo[k], n)
    linhas = [exemplo[k] for k, n in maximo.items() for _ in range(n)]
    return pd.DataFrame(linhas, columns=colunas)


def _col(df: pd.DataFrame, *nomes) -> str | None:
    mapa = {_sem_acento(c): c for c in df.columns}
    return next((mapa[n] for n in nomes if n in mapa), None)


def _negociacoes(df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    c_data, c_tipo = _col(df, "data do negocio"), _col(df, "tipo de movimentacao")
    c_cod = _col(df, "codigo de negociacao")
    c_q, c_p, c_v = _col(df, "quantidade"), _col(df, "preco"), _col(df, "valor")
    grupos: dict[tuple, list[float]] = {}
    avisos = []
    for _, r in df.iterrows():
        # "Renda Fixa" no extrato inclui ETFs de renda fixa negociados em bolsa (ex.: POSB11); CDB, LCI e
        # títulos não têm código de bolsa e caem fora em codigo_do_ativo
        tipo = _sem_acento(r[c_tipo])
        if tipo not in ("compra", "venda"):
            continue
        t, papel = codigo_do_ativo(r[c_cod])
        d, q = _data(r[c_data]), _num(r[c_q])
        if t is None or d is None or not q:
            continue
        if papel == "direito":
            avisos.append(f"{str(r[c_cod]).strip()}: {tipo} de direitos de subscrição em {d:%d/%m/%Y} não entra "
                          "(direito não é cota/ação; o ganho na venda de direitos vai na declaração)")
            continue
        v = _num(r[c_v]) if c_v else None
        if v is None:
            p = _num(r[c_p]) or 0.0
            v = p * q
        g = grupos.setdefault((t, d, tipo), [0.0, 0.0])
        g[0] += q
        g[1] += v
    ops = [{"ticker": t, "tipo": tipo, "quantidade": q, "preco": v / q if q else None, "data": d,
            "origem": "B3 – negociação", "atencao": ""}
           for (t, d, tipo), (q, v) in grupos.items()]
    return ops, avisos


_EVENTOS_MANUAIS = ("incorporacao", "cisao", "restituicao de capital em acoes")


def liquidacoes_da_movimentacao(df: pd.DataFrame) -> list[dict]:
    """Linhas "Transferência - Liquidação" da movimentação: a liquidação (D+2)
    de cada negócio, e também a entrega de ofertas e IPOs (sem preço).
    [{ticker, data, entrada (bool), quantidade, preco}]."""
    c_es, c_data, c_mov = _col(df, "entrada/saida"), _col(df, "data"), _col(df, "movimentacao")
    c_prod, c_q, c_p = _col(df, "produto"), _col(df, "quantidade"), _col(df, "preco unitario")
    saida = []
    for _, r in df.iterrows():
        if _sem_acento(r[c_mov]) != "transferencia - liquidacao":
            continue
        t, papel = codigo_do_ativo(r[c_prod])
        d, q = _data(r[c_data]), _num(r[c_q])
        if t is None or d is None or not q:
            continue
        saida.append({"ticker": t, "data": d, "entrada": _sem_acento(r[c_es]) == "credito", "quantidade": q,
                      "preco": _num(r[c_p]) if c_p else None, "recibo": papel != "ativo"})
    return saida


def lacunas_da_negociacao(negocios: list[dict], liquidacoes: list[dict], folga_dias: int = 7) -> list[dict]:
    """Períodos em que a movimentação mostra liquidações de negócios (com
    preço) mas o extrato de negociação enviado não tem negócio nenhum nos
    dias anteriores: um período que não foi baixado, ou negócios que a B3
    não lista no extrato de negociação (ex.: encerramento de operação
    estruturada).
    [{inicio, fim, liquidacoes, exemplos}]."""
    if not negocios:
        return []
    datas_neg = sorted({o["data"] for o in negocios})
    ini_neg, fim_neg = datas_neg[0], datas_neg[-1]
    sem = []
    for l in liquidacoes:
        # recibo de subscrição liquidado não é negócio de pregão: não indica período faltando
        if (l["preco"] is None or l.get("recibo")
                or not (ini_neg <= l["data"] <= fim_neg + pd.Timedelta(days=folga_dias))):
            continue
        tem = any(l["data"] - pd.Timedelta(days=folga_dias) <= d <= l["data"] for d in datas_neg)
        if not tem:
            sem.append(l)
    lacunas = []
    for l in sorted(sem, key=lambda x: x["data"]):
        if lacunas and (l["data"] - lacunas[-1]["fim"]).days <= 45:
            lacunas[-1]["fim"] = l["data"]
            lacunas[-1]["itens"].append(l)
        else:
            lacunas.append({"inicio": l["data"], "fim": l["data"], "itens": [l]})
    saida = []
    for g in lacunas:
        antes = [d for d in datas_neg if d < g["inicio"]]
        depois = [d for d in datas_neg if d > g["fim"]]
        exemplos = ", ".join(f"{'compra' if l['entrada'] else 'venda'} de {_fmt(l['quantidade'])} {l['ticker']} "
                             f"(liquidada {l['data']:%d/%m/%Y})" for l in g["itens"][:4])
        saida.append({"inicio": (antes[-1] + pd.Timedelta(days=1)) if antes else g["inicio"] - pd.Timedelta(days=7),
                      "fim": (depois[0] - pd.Timedelta(days=1)) if depois else g["fim"],
                      "liquidacoes": len(g["itens"]), "exemplos": exemplos, "itens": g["itens"]})
    return saida


def _movimentacoes(df: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """Eventos da movimentação. Grupamento sai com a quantidade NOVA em
    ``quantidade_nova`` (a diferença depende da posição; ver ``_resolver_grupamentos``)."""
    c_es, c_data, c_mov = _col(df, "entrada/saida"), _col(df, "data"), _col(df, "movimentacao")
    c_prod, c_q = _col(df, "produto"), _col(df, "quantidade")
    c_p, c_v = _col(df, "preco unitario"), _col(df, "valor da operacao")
    ops, avisos = [], []
    df = df.assign(_ord=df[c_data].map(_data)).sort_values("_ord", kind="stable")
    for _, r in df.iterrows():
        mov = _sem_acento(r[c_mov])
        es = _sem_acento(r[c_es])
        t, papel = codigo_do_ativo(r[c_prod])
        d, q = _data(r[c_data]), _num(r[c_q])
        p = _num(r[c_p]) if c_p else None
        v = _num(r[c_v]) if c_v else None
        if t is None or d is None:
            continue
        base = {"ticker": t, "data": d, "origem": "B3 – movimentação", "atencao": ""}
        if mov == "desdobro" and q:
            ops.append({**base, "tipo": "desdobramento", "quantidade": q, "preco": None})
        elif mov == "grupamento" and q is not None:
            ops.append({**base, "tipo": "grupamento", "quantidade": None, "quantidade_nova": q, "preco": None})
        elif mov == "bonificacao em ativos" and q:
            ops.append({**base, "tipo": "bonificacao", "quantidade": q, "preco": None,
                        "atencao": "bonificação: preencha o preço com o custo atribuído por ação (aviso da empresa)"})
        elif mov == "leilao de fracao" and v:
            qtd = v / p if p else q
            if qtd:
                ops.append({**base, "tipo": "venda", "quantidade": round(qtd, 6), "preco": v / qtd,
                            "origem": "B3 – movimentação (leilão de fração)"})
        elif mov in ("direitos exercidos", "cancelamento de subscricao") and es == "credito" and q:
            # estorno: o exercício (ou o pedido) anterior do mesmo direito e quantidade foi desfeito
            for k in range(len(ops) - 1, -1, -1):
                o = ops[k]
                if ("subscrição" in o["origem"] and o["ticker"] == t and o["quantidade"] == q
                        and o["data"] <= d and not o.get("estornada")):
                    ops.pop(k)
                    break
        elif mov == "direitos de subscricao - exercido" and es == "debito" and q:
            ops.append({**base, "tipo": "compra", "quantidade": q, "preco": None,
                        "origem": "B3 – movimentação (subscrição)",
                        "atencao": "subscrição: preencha o preço de emissão por cota/ação (comunicado do emissor)"})
        elif mov == "restituicao de capital" and q and (p or v):
            ops.append({**base, "tipo": "restituicao", "quantidade": q, "preco": p if p else v / q,
                        "origem": "B3 – movimentação (restituição de capital)"})
        elif mov == "resgate" and es == "credito" and v:
            # fundo devolve dinheiro aos cotistas (comum na incorporação ou liquidação): devolução de capital
            avisos.append(f"{t}: Resgate de {_fmt(q)} cotas em {d:%d/%m/%Y} (R$ {_fmt(v)} na B3) — devolução de "
                          "capital: reduz o custo. Lance como Restituição de capital (valor por cota = total ÷ "
                          "cotas); se o fundo foi incorporado, no fundo que recebeu o custo")
        elif any(mov.startswith(e) for e in _EVENTOS_MANUAIS):
            avisos.append(f"{t}: {str(r[c_mov]).strip()} em {d:%d/%m/%Y} ({_fmt(q)} na B3) — evento que muda a "
                          "posição ou o custo; lance à mão na planilha, com o aviso da empresa")
    return ops, avisos


def _fmt(q) -> str:
    if q is None:
        return "—"
    return f"{q:g}".replace(".", ",")


_ORDEM = {"compra": 0, "venda": 1}


def _resolver_grupamentos(ops: list[dict], posicao_inicial: dict[str, list[dict]] | None = None) -> list[str]:
    """Grupamento: a B3 informa a quantidade depois do evento; a planilha
    quer a quantidade que deixou de existir. Calcula pela posição na data
    (operações da planilha em ``posicao_inicial`` + as do extrato)."""
    avisos = []
    por_ticker: dict[str, list[dict]] = {}
    for o in ops:
        por_ticker.setdefault(o["ticker"], []).append(o)
    for t, lista in por_ticker.items():
        if not any(o["tipo"] == "grupamento" and o.get("quantidade_nova") is not None for o in lista):
            continue
        # posição antes do evento: pela planilha, se o ativo está nela; senão, pelo próprio extrato.
        # No mesmo dia, o grupamento vem antes do desdobro (a B3 informa a quantidade logo depois dele).
        da_planilha = [dict(o, _planilha=True) for o in (posicao_inicial or {}).get(t, [])]
        base = da_planilha + [o for o in lista if o["tipo"] == "grupamento"] if da_planilha else list(lista)
        ordem_evento = {"compra": 0, "venda": 1, "grupamento": 2}
        todas = sorted(base, key=lambda o: (o["data"], ordem_evento.get(o["tipo"], 3), bool(o.get("_planilha"))))
        q = 0.0
        for o in todas:
            if o.get("_planilha") and o["tipo"] == "grupamento" and any(
                    x["tipo"] == "grupamento" and x["data"] == o["data"] and not x.get("_planilha") for x in todas):
                continue  # o mesmo grupamento, já lançado na planilha: conta o da B3
            if o["tipo"] == "grupamento" and o.get("quantidade_nova") is not None and not o.get("_planilha"):
                nova = o.pop("quantidade_nova")
                if q > nova + 1e-9:
                    o["quantidade"] = round(q - nova, 6)
                    q = nova
                else:
                    o["quantidade"] = None
                    avisos.append(f"{t}: grupamento em {o['data']:%d/%m/%Y} (ficaram {_fmt(nova)} na B3), mas a "
                                  f"posição antes era de {_fmt(q)} — falta histórico anterior; lance à mão")
                continue
            qo = o.get("quantidade") or 0.0
            if o["tipo"] in ("venda", "grupamento"):
                q -= qo
            elif o["tipo"] != "restituicao":
                q += qo
    for o in ops:
        o.pop("quantidade_nova", None)
    return avisos


def operacoes_dos_extratos(arquivos: list[dict[str, pd.DataFrame]],
                           planilha: pd.DataFrame | None = None) -> dict:
    """Lê os extratos enviados (cada um: abas de ``pd.read_excel``) e devolve
    {"ops": DataFrame (``COLUNAS``; ticker sem .SA), "avisos": [...],
    "periodo": (início, fim) do extrato de negociação ou None,
    "tem_negociacao": bool, "tem_movimentacao": bool, "desconhecidos": int,
    "classes": {ticker: "Ação" | "FII" | "ETF"} das abas Posição dos
    consolidados anuais enviados junto}. ``planilha``: aba Operações
    normalizada, usada para achar a posição antes de um grupamento."""
    from .informe_b3 import ler_posicao_consolidado
    classes: dict[str, str] = {}
    neg, mov, desconhecidos = [], [], 0
    for abas in arquivos:
        tipo, df = identificar_extrato(abas)
        if tipo == "negociacao":
            neg.append(df)
        elif tipo == "movimentacao":
            mov.append(df)
        else:
            pos = ler_posicao_consolidado(abas)
            if pos is None:
                desconhecidos += 1
                continue
            for t, c in zip(pos["ticker"], pos["classe"]):
                if c in ("Ação", "FII", "ETF"):
                    classes[t] = c
    ops, avisos = [], []
    periodo = None
    liquidacoes: list[dict] = []
    negocios: list[dict] = []
    if neg:
        n = _juntar_sem_repetir(neg)
        o, a = _negociacoes(n)
        negocios = o
        ops += o
        avisos += a
        if o:
            datas = [x["data"] for x in o]
            periodo = (min(datas), max(datas))
    if mov:
        m = _juntar_sem_repetir(mov)
        o, a = _movimentacoes(m)
        ops += o
        avisos += a
        liquidacoes = liquidacoes_da_movimentacao(m)
    por_ticker: dict[str, list[dict]] = {}
    for o in _ops_planilha(planilha):
        por_ticker.setdefault(o["ticker"], []).append(o)
    avisos += _resolver_grupamentos(ops, por_ticker)
    for o in ops:
        if o["tipo"] == "grupamento" and o.get("quantidade") is None:
            o["atencao"] = "grupamento: preencha a quantidade de ações que deixou de existir"
    df = pd.DataFrame(ops, columns=[c for c in COLUNAS if c != "tipo_ativo"])
    df.insert(5, "tipo_ativo", None)
    if len(df):
        df = df.sort_values(["data", "ticker"]).reset_index(drop=True)
    return {"ops": df, "avisos": avisos, "periodo": periodo, "tem_negociacao": bool(neg),
            "tem_movimentacao": bool(mov), "desconhecidos": desconhecidos, "classes": classes,
            "liquidacoes": liquidacoes, "lacunas": lacunas_da_negociacao(negocios, liquidacoes)}


# ---------------------------------------------------------------------------
# Junção com a planilha
# ---------------------------------------------------------------------------

_NOME_TIPO = {"compra": "Compra", "venda": "Venda", "bonificacao": "Bonificação", "desdobramento": "Desdobramento",
              "grupamento": "Grupamento", "restituicao": "Restituição de capital"}


def nome_do_tipo(tipo: str) -> str:
    return _NOME_TIPO.get(tipo, tipo)


def _ops_planilha(df_operacoes: pd.DataFrame | None) -> list[dict]:
    if df_operacoes is None or df_operacoes.empty:
        return []
    saida = []
    for i, r in df_operacoes.iterrows():
        tipo = normalizar_tipo_operacao(r["tipo"])
        d = _data(r["data"])
        q = _num(r["quantidade"])
        if tipo is None or d is None or q is None:
            continue
        t = normalizar_ticker(r["ticker"])[0]
        preco = _num(r["preco"])
        if tipo == "compra" and preco == 0:
            tipo = "bonificacao"  # compra a preço 0 = bonificação (mesma regra do cálculo)
        saida.append({"i": i, "ticker": t.removesuffix(".SA"), "b3": t.endswith(".SA"), "tipo": tipo,
                      "quantidade": abs(q), "preco": preco, "data": d})
    return saida


def _iguais(a: float | None, b: float | None) -> bool:
    """Quantidades iguais, com folga para frações de leilão (0,2 × 0,1997)."""
    if a is None or b is None:
        return False
    return abs(a - b) <= max(1e-6, 0.001 * abs(b), 0.01 if min(abs(a), abs(b)) < 1 else 0.0)


def _saldo(ops: list[dict]) -> tuple[float, float]:
    """(posição final, maior falta) de uma lista de operações de um ativo:
    a falta é quanto a posição ficou negativa — histórico anterior ao extrato."""
    q, falta = 0.0, 0.0
    for o in sorted(ops, key=lambda o: (o["data"], _ORDEM.get(o["tipo"], 2))):
        qo = _num(o.get("quantidade")) or 0.0
        if o["tipo"] in ("venda", "grupamento"):
            q -= qo
        elif o["tipo"] != "restituicao":
            q += qo
        falta = max(falta, -q)
    return q, falta


def _juntar_trocas_de_codigo(por_ticker: dict[str, list[dict]], da_planilha: set, trocas: list) -> None:
    """Troca de código dentro do próprio extrato (ex.: MBLY3 -> TOKY3): um
    código que fica com posição parada e outro que começa vendendo
    exatamente essa quantidade depois da última operação do primeiro viram
    um ativo só, com o código novo."""
    for novo in list(por_ticker):
        if novo in da_planilha or novo not in por_ticker:
            continue
        _, falta = _saldo(por_ticker[novo])
        if falta <= 1e-6:
            continue
        inicio_novo = min(o["data"] for o in por_ticker[novo])
        for antigo in list(por_ticker):
            if antigo in (novo,) or antigo in da_planilha:
                continue
            final, falta_antigo = _saldo(por_ticker[antigo])
            if (falta_antigo <= 1e-6 and abs(final - falta) <= 1e-6
                    and max(o["data"] for o in por_ticker[antigo]) < inicio_novo):
                for o in por_ticker.pop(antigo):
                    o["ticker"] = novo
                    o["atencao"] = (o.get("atencao") + "; " if o.get("atencao") else "") + f"código antigo {antigo}"
                    por_ticker[novo].append(o)
                trocas.append({"planilha": novo, "b3": antigo, "data": inicio_novo, "tipo": "troca"})
                break


_CLASSE_ISIN = {"3": ("ACNOR",), "4": ("ACNPR",), "5": ("ACNPA",), "6": ("ACNPB",), "11": ("CTF", "UNT", "CDAM")}


def escolher_subscricao(ticker: str, data_exercicio, subscricoes: list[dict]) -> dict | None:
    """Entre as subscrições publicadas pela B3 para o emissor, a do ativo
    (ON, PN, cota de FII ou unit, pelo ISIN) cujo período contém a data do
    exercício: depois da data-com e até alguns dias após a subscrição."""
    num = re.sub(r"^[A-Z][A-Z0-9]{3}", "", ticker.removesuffix(".SA"))
    classes = _CLASSE_ISIN.get(num, ())
    d = pd.Timestamp(data_exercicio)
    melhores = []
    for s in subscricoes:
        if classes and not any(c in s["isin"] for c in classes):
            continue
        com = s.get("data_com")
        fim = s.get("data_subscricao") or s.get("periodo_fim") or (com + pd.Timedelta(days=60) if com else None)
        if com is None or fim is None:
            continue
        if com <= d <= fim + pd.Timedelta(days=20):  # exercício de sobras vem alguns dias depois
            melhores.append(((d - com).days, s))
    return min(melhores, key=lambda x: x[0])[1] if melhores else None


def _sugerir_precos(novas: list[dict], buscar) -> dict:
    """Preço de subscrição sugerido pela B3 para as linhas de subscrição sem
    preço. ``buscar(emissor, fundo) -> [subscrições]`` (pode levantar erro)."""
    sugeridos, falhou, erro = 0, False, ""
    cache: dict = {}
    for n in novas:
        if n.get("preco") is not None or "subscrição" not in str(n.get("origem")):
            continue
        t = n["ticker"]
        fundo_primeiro = n.get("tipo_ativo") == "FII" or (t.endswith("11") and n.get("tipo_ativo") != "Ação")
        escolha = None
        for fundo in ((True, False) if fundo_primeiro else (False,)):
            chave = (t[:4], fundo)
            if chave not in cache:
                try:
                    cache[chave] = buscar(t[:4], fundo)
                except Exception as e:
                    cache[chave] = None
                    falhou = True
                    erro = erro or f"{type(e).__name__}: {e}"[:160]
            if cache[chave]:
                escolha = escolher_subscricao(t, n["data"], cache[chave])
                if escolha:
                    break
        if escolha:
            n["preco"] = escolha["preco"]
            com = escolha.get("data_com")
            n["atencao"] = (f"preço de emissão sugerido pela B3 (R$ {escolha['preco']:.2f}".replace(".", ",")
                            + (f", data-com {com:%d/%m/%Y}" if com is not None else "") + "): confira")
            sugeridos += 1
    return {"sugeridos": sugeridos, "b3_falhou": falhou, "erro": erro}


def juntar_com_planilha(df_operacoes: pd.DataFrame | None, extratos: dict,
                        tipos_conhecidos: dict[str, str] | None = None, incluir_encerrados: bool = False,
                        hoje=None, inicio_resumo: dict[str, pd.Timestamp] | None = None,
                        buscar_subscricoes=None) -> dict:
    """Junta a aba Operações (normalizada) com as operações dos extratos. A
    planilha prevalece:

    - ativo que está na planilha: do extrato entra só o que é a partir da
      primeira linha dele na planilha (antes disso, a planilha já resume a
      posição, por exemplo com uma compra pelo preço médio) e não casa com
      nenhuma linha (mesmo tipo; data da planilha de 0 a 6 dias depois da B3;
      quantidade de uma linha ou soma de até 3 do mesmo dia). Mesmo tipo e
      data com outra quantidade: vale a planilha, e a diferença é avisada;
    - ativo que não está na planilha: entra se tiver posição hoje ou se
      foi encerrado no ano passado ou neste (as vendas contam para o IR);
      com ``incluir_encerrados``, também os encerrados antes. Se o extrato não
      cobre o começo da posição (venda maior que as compras), entra uma
      compra inicial SEM preço, marcada para preencher;
    - mesma operação com outro código (ex.: MBLY3 na B3, TOKY3 na planilha:
      mesmo tipo, data e quantidade) conta como casada.

    Devolve {"operacoes": DataFrame (ticker, tipo, quantidade, preco, data,
    tipo_ativo, origem, atencao): a planilha e, depois, o que veio da B3;
    "adicionadas": DataFrame das linhas novas; "diferencas": [dict];
    "so_planilha": [dict]; "casadas": int; "antes_da_planilha": int;
    "encerrados_fora": [ticker]}.
    ``tipos_conhecidos``: ticker sem .SA -> "Ação", "FII" ou "ETF"."""
    pl = _ops_planilha(df_operacoes)
    b3 = extratos["ops"]
    inicio_planilha: dict[str, pd.Timestamp] = {}
    for o in pl:
        inicio_planilha[o["ticker"]] = min(o["data"], inicio_planilha.get(o["ticker"], o["data"]))
    for t, d in (inicio_resumo or {}).items():  # aba Resumo (planilhas antigas): a posição parte dessa data
        t = normalizar_ticker(t)[0].removesuffix(".SA")
        d = _data(d)
        if d is not None:
            inicio_planilha[t] = min(d, inicio_planilha.get(t, d))
    usados: set = set()
    casadas = antes = 0
    diferencas = []
    sem_par: list[dict] = []
    tipos = {**extratos.get("classes", {}), **(tipos_conhecidos or {})}
    if df_operacoes is not None and "tipo_ativo" in df_operacoes.columns:
        for _, r in df_operacoes.iterrows():
            if isinstance(r["tipo_ativo"], str) and r["tipo_ativo"].strip():
                tipos.setdefault(normalizar_ticker(r["ticker"])[0].removesuffix(".SA"), r["tipo_ativo"].strip())
    for _, x in b3.iterrows():
        x = {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in x.to_dict().items()}
        ini = inicio_planilha.get(x["ticker"])
        if ini is not None and (x["data"] < ini - pd.Timedelta(days=JANELA_DIAS)
                                or (x["tipo"] not in ("compra", "venda") and x["data"] <= ini)):
            antes += 1
            continue
        negocio = x["tipo"] in ("compra", "venda") and x["origem"] == "B3 – negociação"
        janela_ini = x["data"] - pd.Timedelta(days=0 if negocio else JANELA_DIAS)
        # subscrição: a planilha costuma ter a data em que as cotas chegaram, semanas depois do exercício
        dias_fim = JANELA_SUBSCRICAO_DIAS if "subscrição" in str(x["origem"]) else JANELA_DIAS
        cand = [o for o in pl if o["i"] not in usados and o["ticker"] == x["ticker"] and o["tipo"] == x["tipo"]
                and janela_ini <= o["data"] <= x["data"] + pd.Timedelta(days=dias_fim)]
        achou = None
        if x["quantidade"] is not None and x["tipo"] != "restituicao":
            for k in (1, 2, 3):
                for comb in itertools.combinations(cand, k):
                    if len({o["data"] for o in comb}) == 1 and _iguais(sum(o["quantidade"] for o in comb),
                                                                       x["quantidade"]):
                        achou = comb
                        break
                if achou:
                    break
        elif cand:
            achou = (cand[0],)
        if achou:
            casadas += 1
            for o in achou:
                usados.add(o["i"])
            com_preco = [o for o in achou if o["preco"]]
            if x["tipo"] in ("compra", "venda") and x["preco"] and com_preco:
                p_pl = sum(o["preco"] * o["quantidade"] for o in com_preco) / sum(o["quantidade"] for o in com_preco)
                if abs(p_pl / x["preco"] - 1) > TOLERANCIA_PRECO:
                    diferencas.append({"ticker": x["ticker"], "data": x["data"], "tipo": x["tipo"],
                                       "planilha": f"preço {p_pl:.2f}".replace(".", ","),
                                       "b3": f"preço {x['preco']:.2f}".replace(".", ","),
                                       "o_que": "preço diferente: confira (custos lançados no preço?)"})
            continue
        if cand:  # mesmo ativo, tipo e data, outra quantidade: vale a planilha, mas avisa
            o = cand[0]
            usados.add(o["i"])
            casadas += 1
            diferencas.append({"ticker": x["ticker"], "data": x["data"], "tipo": x["tipo"],
                               "planilha": f"{_fmt(o['quantidade'])} em {o['data']:%d/%m/%Y}",
                               "b3": f"{_fmt(x['quantidade'])} em {x['data']:%d/%m/%Y}",
                               "o_que": "quantidade diferente: vale a da planilha; confira"})
            continue
        sem_par.append(x)
    # troca de código: mesma operação (tipo, data, quantidade) com outro código na planilha
    restantes, trocas = [], []
    for x in sem_par:
        par = next((o for o in pl if o["i"] not in usados and o["ticker"] != x["ticker"] and o["tipo"] == x["tipo"]
                    and o["data"] == x["data"] and x["tipo"] in ("compra", "venda")
                    and _iguais(o["quantidade"], x["quantidade"])), None)
        if par is not None:
            usados.add(par["i"])
            casadas += 1
            trocas.append({"planilha": par["ticker"], "b3": x["ticker"], "data": x["data"], "tipo": x["tipo"]})
        else:
            restantes.append(x)
    # ativos fora da planilha: os com posição hoje e os encerrados no ano passado ou neste (contam
    # para o IR); os encerrados antes disso, só se pedido
    novas, encerrados = [], []
    por_ticker: dict[str, list[dict]] = {}
    for x in restantes:
        por_ticker.setdefault(x["ticker"], []).append(x)
    _juntar_trocas_de_codigo(por_ticker, set(inicio_planilha), trocas)
    corte_ir = pd.Timestamp(pd.Timestamp(hoje or pd.Timestamp.today()).year - 1, 1, 1)
    for t, lista in por_ticker.items():
        if t in inicio_planilha:
            # não deixa uma linha da B3 tornar negativa a posição da planilha (ex.: fração vendida em
            # leilão que a planilha nunca teve): fica de fora, com aviso
            base_pl = [{"data": o["data"], "tipo": o["tipo"], "quantidade": o["quantidade"]} for o in pl
                       if o["ticker"] == t]
            aceitas = []
            for x in sorted(lista, key=lambda o: (o["data"], _ORDEM.get(o["tipo"], 2))):
                if x["tipo"] in ("venda", "grupamento"):
                    q_antes, _ = _saldo([o for o in base_pl + aceitas if o["data"] <= x["data"]])
                    _, falta_antes = _saldo(base_pl + aceitas)
                    _, falta_depois = _saldo(base_pl + aceitas + [x])
                    if (x["quantidade"] or 0.0) > q_antes + 1e-6 or falta_depois > falta_antes + 1e-6:
                        diferencas.append({"ticker": t, "data": x["data"], "tipo": x["tipo"],
                                           "planilha": f"posição {_fmt(round(q_antes, 6))}",
                                           "b3": f"{_fmt(x['quantidade'])}",
                                           "o_que": "não entrou: a planilha não tem essa quantidade nessa data "
                                                    "(fração de evento?); confira"})
                        continue
                aceitas.append(x)
            novas += aceitas
            continue
        final, falta = _saldo(lista)
        if final <= 1e-6 and not incluir_encerrados and max(o["data"] for o in lista) < corte_ir:
            encerrados.append(t)
            continue
        if falta > 1e-6:
            primeira = min(o["data"] for o in lista)
            oferta = [l for l in extratos.get("liquidacoes", []) if l["ticker"] == t and l["entrada"]
                      and l["preco"] is None and l["data"] <= primeira + pd.Timedelta(days=5)]
            if oferta:  # entregue sem preço pela B3: oferta pública, IPO ou recibo de oferta
                o = max(oferta, key=lambda l: l["data"])
                novas.append({"ticker": t, "tipo": "compra", "quantidade": round(falta, 6), "preco": None,
                              "data": o["data"], "origem": f"oferta, IPO ou cisão (entregue pela B3 em "
                                                           f"{o['data']:%d/%m/%Y})",
                              "atencao": "oferta/IPO/cisão: preencha o preço pago ou o custo transferido "
                                         "(nota da oferta, aviso da empresa ou informe da corretora)"})
            else:
                novas.append({"ticker": t, "tipo": "compra", "quantidade": round(falta, 6), "preco": None,
                              "data": primeira - pd.Timedelta(days=1), "origem": "posição anterior ao extrato da B3",
                              "atencao": "posição que você já tinha antes do extrato: preencha a data de compra e "
                                         "o preço médio (corretora ou declaração de IR)"})
        novas += lista
    for n in novas:
        n["tipo_ativo"] = tipos.get(n["ticker"])
    precos_b3 = (_sugerir_precos(novas, buscar_subscricoes) if buscar_subscricoes
                 else {"sugeridos": 0, "b3_falhou": False, "erro": ""})
    for n in novas:
        if not n["tipo_ativo"]:
            n["atencao"] = (n.get("atencao") + "; " if n.get("atencao") else "") + "confira o Tipo Ativo"
    so_planilha = []
    periodo = extratos.get("periodo")
    if periodo:
        for o in pl:
            if (o["i"] not in usados and o["b3"] and o["tipo"] in ("compra", "venda")
                    and periodo[0] <= o["data"] <= periodo[1] + pd.Timedelta(days=JANELA_DIAS)):
                so_planilha.append({"ticker": o["ticker"], "data": o["data"], "tipo": o["tipo"],
                                    "quantidade": o["quantidade"]})
    adicionadas = pd.DataFrame(novas, columns=COLUNAS)
    if len(adicionadas):
        adicionadas = adicionadas.sort_values(["data", "ticker"]).reset_index(drop=True)
    base = (df_operacoes.copy() if df_operacoes is not None else
            pd.DataFrame(columns=["ticker", "tipo", "quantidade", "preco", "data", "tipo_ativo"]))
    if "tipo_ativo" not in base.columns:
        base["tipo_ativo"] = None
    base["origem"] = base["origem"] if "origem" in base.columns else "planilha"
    base["atencao"] = ""
    novas_fmt = adicionadas.assign(ticker=adicionadas["ticker"].map(lambda t: t + ".SA"),
                                   tipo=adicionadas["tipo"].map(nome_do_tipo))
    juntas = pd.concat([base[COLUNAS], novas_fmt[COLUNAS]], ignore_index=True)
    # avisos dos extratos só dos ativos que ficaram na carteira (planilha ou adicionados)
    na_carteira = set(inicio_planilha) | set(adicionadas["ticker"])
    avisos = [a for a in extratos.get("avisos", []) if a.split(":")[0] in na_carteira]
    # período fora do extrato de negociação: só interessa se envolve ativos acompanhados nessa data
    lacunas = []
    for lac in extratos.get("lacunas", []):
        itens = [l for l in lac.get("itens", []) if l["ticker"] in set(adicionadas["ticker"])
                 or (l["ticker"] in inicio_planilha and l["data"] >= inicio_planilha[l["ticker"]])]
        if itens:
            lacunas.append({**lac, "liquidacoes": len(itens), "itens": itens, "exemplos": ", ".join(
                f"{'compra' if l['entrada'] else 'venda'} de {_fmt(l['quantidade'])} {l['ticker']} "
                f"(liquidada {l['data']:%d/%m/%Y})" for l in itens[:4])})
    return {"operacoes": juntas, "adicionadas": adicionadas, "diferencas": diferencas, "so_planilha": so_planilha,
            "trocas": trocas, "casadas": casadas, "antes_da_planilha": antes, "encerrados_fora": sorted(encerrados),
            "avisos": avisos, "lacunas": lacunas, "precos_sugeridos": precos_b3["sugeridos"], "b3_falhou": precos_b3["b3_falhou"],
            "b3_erro": precos_b3["erro"]}


def posicoes_negativas(operacoes: pd.DataFrame) -> list[str]:
    """Venda (ou grupamento) maior que a posição na data, depois da junção:
    em geral, falta o histórico anterior ao extrato (a compra inicial)."""
    avisos = []
    df = operacoes.copy()
    df["k_ticker"] = df["ticker"].map(lambda t: normalizar_ticker(t)[0])
    df["k_tipo"] = df["tipo"].map(normalizar_tipo_operacao)
    df["k_data"] = df["data"].map(_data)
    for t, g in df.groupby("k_ticker"):
        g = g.dropna(subset=["k_tipo", "k_data"])
        g = g.assign(k_ordem=g["k_tipo"].map(lambda x: _ORDEM.get(x, 2))).sort_values(["k_data", "k_ordem"])
        q = 0.0
        primeira = g["k_data"].min()
        for r in g.itertuples():
            qo = _num(r.quantidade) or 0.0
            if r.k_tipo in ("venda", "grupamento"):
                if qo > q + 0.01:
                    avisos.append(f"{t.removesuffix('.SA')}: {nome_do_tipo(r.k_tipo).lower()} de {_fmt(qo)} em "
                                  f"{r.k_data:%d/%m/%Y} maior que a posição ({_fmt(round(q, 4))}). Falta a compra "
                                  f"anterior a {primeira:%d/%m/%Y}: lance na planilha a posição que você já tinha.")
                    break
                q -= qo
            elif r.k_tipo != "restituicao":
                q += qo
    return avisos


def operacoes_para_analise(operacoes: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """As operações juntadas, prontas para o cálculo: compras e bonificações
    da B3 sem preço (subscrição, posição anterior ao extrato, custo atribuído
    não informado) entram com custo 0 — a quantidade fica certa e o preço
    médio fica abaixo do real até o usuário preencher. Devolve (operações,
    nº de linhas com custo 0). Grupamento sem quantidade fica de fora."""
    df = operacoes.copy()
    tipo = df["tipo"].map(normalizar_tipo_operacao)
    sem_preco = df["preco"].isna() & tipo.isin(["compra", "bonificacao"])
    df.loc[sem_preco, "preco"] = 0.0
    df = df[~(tipo.isin(["grupamento"]) & df["quantidade"].isna())]
    return df, int(sem_preco.sum())


# ---------------------------------------------------------------------------
# Planilha montada (para baixar)
# ---------------------------------------------------------------------------

_AMARELO = "FFF3C4"


_ROTULO_TIPO = {"acao": "Ação", "acao_us": "Ação", "fii": "FII", "etf_br": "ETF", "etf_us": "ETF"}


def planilha_montada_xlsx(operacoes: pd.DataFrame, prejuizos: dict | None = None, hoje=None,
                          tipos: dict[str, str] | None = None) -> bytes:
    """Arquivo no formato do modelo — abas Instruções, Operações (Ticker,
    Tipo, Quantidade, Preço, Data, Tipo Ativo, Origem, O que fazer) e IR —
    com as operações juntadas (planilha + B3), em ordem de data. Linhas que
    pedem atenção ficam em amarelo, com o que fazer. ``prejuizos``: aba IR
    lida da planilha ({ano: {"acoes", "fii"}}). ``tipos``: ticker (com .SA) ->
    tipo interno do painel ("acao", "fii", "etf_br"...), para preencher o
    Tipo Ativo que ficou em branco (o mesmo que a análise usa)."""
    import io

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    hoje = pd.Timestamp(hoje or pd.Timestamp.today())
    df = operacoes.copy()
    df["k_data"] = df["data"].map(_data)
    df = df.sort_values(["k_data", "ticker"], kind="stable")
    wb = Workbook()

    def cabecalho(ws, nomes, larguras):
        ws.append(nomes)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="1E3A8A")
            c.alignment = Alignment(horizontal="center")
        for i, w in enumerate(larguras):
            ws.column_dimensions[chr(65 + i)].width = w
        ws.freeze_panes = "A2"

    ops = wb.active
    ops.title = "Operações"
    cabecalho(ops, ["Ticker", "Tipo", "Quantidade", "Preço", "Data", "Tipo Ativo", "Origem", "O que fazer"],
              [13, 22, 12, 12, 12, 11, 34, 70])
    amarelo = PatternFill("solid", fgColor=_AMARELO)
    n_amarelas = 0
    for r in df.itertuples():
        tipo = normalizar_tipo_operacao(r.tipo)
        tipo_txt = nome_do_tipo(tipo) if tipo else r.tipo
        q = _num(r.quantidade)
        p = _num(r.preco)
        if tipo in ("desdobramento", "grupamento"):
            p = None
        tipo_ativo = r.tipo_ativo if isinstance(r.tipo_ativo, str) and r.tipo_ativo.strip() else None
        atencao = str(r.atencao or "")
        if tipo_ativo is None and tipos:
            tipo_ativo = _ROTULO_TIPO.get(tipos.get(normalizar_ticker(r.ticker)[0]))
            if tipo_ativo:
                atencao = "; ".join(p for p in atencao.split("; ") if p and p != "confira o Tipo Ativo")
        ops.append([str(r.ticker), tipo_txt, q, p, r.k_data.to_pydatetime() if r.k_data is not None else r.data,
                    tipo_ativo, str(r.origem or ""), atencao or None])
        linha = ops.max_row
        ops.cell(linha, 4).number_format = "#,##0.00####"
        ops.cell(linha, 5).number_format = "DD/MM/YYYY"
        if atencao:
            n_amarelas += 1
            for c in range(1, 9):
                ops.cell(linha, c).fill = amarelo
    for faixa, opcoes in (("B2:B5000", "Compra,Venda,Bonificação,Desdobramento,Grupamento,Restituição de capital"),
                          ("F2:F5000", "Ação,FII,ETF")):
        dv = DataValidation(type="list", formula1=f'"{opcoes}"', allow_blank=True)
        ops.add_data_validation(dv)
        dv.add(faixa)
    ops.auto_filter.ref = f"A1:H{ops.max_row}"

    ir = wb.create_sheet("IR")
    cabecalho(ir, ["Ano", "Prejuízo ações", "Prejuízo FIIs"], [10, 18, 18])
    for ano, v in sorted((prejuizos or {}).items()) or [(hoje.year - 1, {"acoes": 0.0, "fii": 0.0})]:
        ir.append([int(ano), float(v.get("acoes") or 0.0), float(v.get("fii") or 0.0)])
    for linha in ir.iter_rows(min_row=2, min_col=2, max_col=3):
        for c in linha:
            c.number_format = "#,##0.00"

    instr = wb.create_sheet("Instruções", 0)
    instr.column_dimensions["A"].width = 112
    textos = [
        ("Planilha montada pelo painel", "titulo"),
        (f"Gerada em {hoje:%d/%m/%Y} com a sua planilha (se enviada) e os extratos da B3. A coluna Origem diz de "
         "onde veio cada linha.", None),
        (f"1. Linhas em amarelo ({n_amarelas}): veja a coluna \"O que fazer\" — em geral, preencher o preço "
         "(subscrição, custo atribuído da bonificação, posição anterior ao extrato) ou o Tipo Ativo. Depois de "
         "preencher, pode apagar o texto e a cor.", None),
        ("2. Confira as demais linhas como quiser: pode editar, acrescentar ou apagar. Quantidades e preços sempre "
         "positivos; data do negócio (dd/mm/aaaa).", None),
        ("3. Da próxima vez, envie esta planilha junto com os extratos novos da B3: o painel acrescenta só o que "
         "faltar.", None),
        ("4. Aba IR (opcional): prejuízo a compensar em 31/12 de cada ano, da sua declaração.", None),
        ("", None),
        ("A planilha enviada fica só na sua sessão do navegador: não é gravada no servidor.", "nota"),
    ]
    for texto, estilo in textos:
        instr.append([texto or None])
        cel = instr.cell(instr.max_row, 1)
        cel.alignment = Alignment(wrap_text=True, vertical="top")
        if estilo == "titulo":
            cel.font = Font(bold=True, size=13, color="1E3A8A")
        elif estilo == "nota":
            cel.font = Font(italic=True, color="4B5563")
        elif len(texto) > 110:
            instr.row_dimensions[instr.max_row].height = 32
    wb.active = 0
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
