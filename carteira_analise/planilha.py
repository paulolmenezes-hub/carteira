"""Processamento de carteira combinando duas abas (Resumo + Operações) de
uma planilha — mesmo modelo de dados usado na Seção 9.3 do notebook do
protótipo, agora testado como parte do pacote (Seção 3.2.2 do Relatório:
"o usuário faz upload da planilha e vê o resultado").

Modelo de dados: a aba **Resumo** é o ponto de partida (posição inicial de
cada ativo — o "saldo de abertura"); a aba **Operações** traz as
movimentações feitas a partir dali. As duas são combinadas por ativo: a
posição inicial (se existir) entra como a primeira "compra" sintética, e
cada operação lançada depois se soma em cima dela — igual um extrato. Um
ativo pode ter só Resumo, só Operações, ou as duas (mais comum).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import math

import pandas as pd

from .ganhos import Operacao, avaliar_operacoes

_PADRAO_TICKER_B3 = re.compile(r"^[A-Z][A-Z0-9]{3}\d{1,2}$")


_RECIBO_FII = re.compile(r"[A-Z][A-Z0-9]{3}1[2-5]")


def normalizar_ticker(ticker_bruto: str) -> tuple[str, bool]:
    """Limpa espaços e, se o ticker parecer um código B3 (4 letras + 1-2
    dígitos) sem o sufixo '.SA', completa automaticamente — ex: 'POMO4' ->
    'POMO4.SA'. Devolve (ticker_normalizado, foi_corrigido)."""
    t = str(ticker_bruto).strip().upper()
    # recibo/direito de subscrição de FII (XPML12, XPML13, XPML14, XPML15) vira o fundo (XPML11): as cotas
    # compradas na oferta se convertem nele
    base = t[:-3] if t.endswith(".SA") else t
    if _RECIBO_FII.fullmatch(base):
        return base[:4] + "11.SA", True
    if t.endswith(".SA") or "." in t or "-" in t:
        return t, False
    if _PADRAO_TICKER_B3.match(t):
        return t + ".SA", True
    return t, False


def _normalizar_nome_coluna(c: str) -> str:
    c = str(c).strip().lower()
    mapa_acentos = (
        ("á", "a"), ("à", "a"), ("â", "a"), ("ã", "a"),
        ("é", "e"), ("ê", "e"),
        ("í", "i"),
        ("ó", "o"), ("ô", "o"), ("õ", "o"),
        ("ú", "u"), ("ü", "u"),
        ("ç", "c"),
    )
    for de, para in mapa_acentos:
        c = c.replace(de, para)
    return c.replace("_", " ")


_MILHAR_SEM_DECIMAL = re.compile(r"^-?\d{1,3}(\.\d{3})+$")
_DATA_ISO = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}")
_EPOCA_EXCEL = pd.Timestamp("1899-12-30")


def ler_numero(valor):
    """Número de uma célula, no formato brasileiro ou não.

    Células digitadas como texto ou coladas do extrato da corretora chegam
    como '6,20', '1.000', 'R$ 4,33' — antes, ``float()`` recusava a vírgula
    (e a linha era ignorada) e lia '1.000' como 1. Vazio vira NaN; texto que
    não é número levanta ValueError."""
    if valor is None or isinstance(valor, bool):
        raise ValueError(f"número ilegível ({valor!r})")
    if isinstance(valor, (int, float)):
        return float(valor)
    texto = str(valor).strip().replace("\xa0", "").replace(" ", "")
    for simbolo in ("R$", "US$", "$"):
        texto = texto.replace(simbolo, "")
    if texto == "" or texto.lower() == "nan":
        return float("nan")
    if "," in texto:
        texto = texto.replace(".", "").replace(",", ".")
    elif _MILHAR_SEM_DECIMAL.match(texto):
        texto = texto.replace(".", "")
    return float(texto)


def ler_data(valor) -> pd.Timestamp:
    """Data de uma célula: data do Excel, texto dd/mm/aaaa (dia primeiro —
    pd.Timestamp('03/07/2024') daria 7 de março) ou número de série do
    Excel (célula sem formato de data). Levanta ValueError se ilegível."""
    if isinstance(valor, bool):
        raise ValueError(f"data ilegível ({valor!r})")
    if isinstance(valor, (int, float)):
        if valor != valor:
            raise ValueError("data vazia")
        if 20000 <= valor <= 80000:  # de 1954 a 2119 como número de série
            return _EPOCA_EXCEL + pd.Timedelta(days=float(valor))
        raise ValueError(f"data ilegível ({valor!r})")
    if isinstance(valor, str):
        texto = valor.strip()
        data = pd.to_datetime(texto, dayfirst=not _DATA_ISO.match(texto), errors="coerce")
    else:
        data = pd.Timestamp(valor)
    if data is None or pd.isna(data):
        raise ValueError(f"data ilegível ({valor!r})")
    return pd.Timestamp(data)


def _converter_coluna(serie: pd.Series, leitor) -> pd.Series:
    """Aplica o leitor célula a célula; o que não der para ler fica como
    estava, para o aviso de linha ignorada mostrar o valor original."""
    def conv(v):
        try:
            return leitor(v)
        except (ValueError, TypeError, OverflowError):
            return v
    return serie.map(conv).astype(object)


# ---------------------------------------------------------------- tipo de ativo
# Coluna opcional nas abas Resumo e Operações (ex.: "Tipo de ativo" com
# "Ação", "FII", "ETF"). O mercado (B3 ou EUA) vem do ticker: .SA é B3.
_NOMES_COLUNA_TIPO_ATIVO = ("tipo ativo", "tipo de ativo", "tipo do ativo", "classe", "classe de ativo",
                            "classe do ativo", "categoria", "tipo de investimento", "ativo tipo")
_ROTULOS_TIPO_ATIVO = {
    "acao": "acao", "acoes": "acao", "acao b3": "acao", "acao (b3)": "acao", "acao br": "acao",
    "stock": "acao", "acao eua": "acao", "acao (eua)": "acao", "acao us": "acao",
    "fii": "fii", "fiis": "fii", "fii (b3)": "fii", "fii b3": "fii", "fundo imobiliario": "fii",
    "fundos imobiliarios": "fii", "fundo de investimento imobiliario": "fii",
    "etf": "etf", "etfs": "etf", "etf b3": "etf", "etf (b3)": "etf", "etf eua": "etf", "etf (eua)": "etf",
    "etf us": "etf",
}


def normalizar_tipo_ativo(valor, ticker: str) -> str | None:
    """'Ação', 'FII', 'ETF', 'Ação (EUA)'... -> 'acao', 'fii', 'acao_us',
    'etf_br' ou 'etf_us' (o mercado sai do ticker). None se vazio ou
    desconhecido."""
    if valor is None or (isinstance(valor, float) and valor != valor):
        return None
    base = _ROTULOS_TIPO_ATIVO.get(" ".join(_normalizar_nome_coluna(str(valor)).split()))
    if base is None:
        return None
    b3 = normalizar_ticker(ticker)[0].endswith(".SA")
    if base == "fii":
        return "fii"
    if base == "acao":
        return "acao" if b3 else "acao_us"
    return "etf_br" if b3 else "etf_us"


def _achar_coluna_tipo_ativo(df: pd.DataFrame, usadas: set) -> object | None:
    """Coluna do tipo de ativo: pelo cabeçalho ou, sem cabeçalho conhecido,
    uma coluna extra cujos valores preenchidos são todos tipos de ativo."""
    for col in df.columns:
        if col not in usadas and " ".join(_normalizar_nome_coluna(col).split()) in _NOMES_COLUNA_TIPO_ATIVO:
            return col
    for col in df.columns:
        if col in usadas:
            continue
        valores = df[col].dropna()
        valores = valores[valores.astype(str).str.strip() != ""]
        if len(valores) and all(normalizar_tipo_ativo(v, "X") is not None for v in valores):
            return col
    return None


_ROTULO_TIPO_CURTO = {"acao": "Ação", "acao_us": "Ação (EUA)", "fii": "FII",
                      "etf_br": "ETF", "etf_us": "ETF (EUA)"}


def tipos_da_planilha(df_resumo: pd.DataFrame | None,
                      df_operacoes: pd.DataFrame | None) -> tuple[dict[str, str], list[str]]:
    """Tipo de cada ativo informado na planilha (coluna opcional
    ``tipo_ativo`` das abas Resumo e Operações). Devolve (tipos, avisos);
    se o mesmo ticker aparecer com tipos diferentes, vale o da aba Resumo
    (ou o mais frequente nas Operações) e sai um aviso."""
    do_resumo: dict[str, str] = {}
    das_operacoes: dict[str, list[str]] = {}
    onde: dict[str, dict[str, list[str]]] = {}  # ticker -> tipo -> ["Resumo linha 3", ...]
    for df, aba in ((df_resumo, "Resumo"), (df_operacoes, "Operações")):
        if df is None or "tipo_ativo" not in df.columns:
            continue
        for idx, row in df.iterrows():
            ticker = normalizar_ticker(row["ticker"])[0]
            tipo = normalizar_tipo_ativo(row["tipo_ativo"], ticker)
            if not tipo:
                continue
            if aba == "Resumo":
                do_resumo.setdefault(ticker, tipo)
            else:
                das_operacoes.setdefault(ticker, []).append(tipo)
            # linha no Excel: índice do pandas + 2 (cabeçalho na linha 1)
            linha = f"{aba} linha {idx + 2}" if isinstance(idx, int) else aba
            onde.setdefault(ticker, {}).setdefault(tipo, []).append(linha)
    tipos, avisos = {}, []
    for ticker in sorted(set(do_resumo) | set(das_operacoes)):
        lista = ([do_resumo[ticker]] if ticker in do_resumo else []) + das_operacoes.get(ticker, [])
        escolhido = do_resumo.get(ticker) or max(sorted(set(lista)), key=lista.count)
        tipos[ticker] = escolhido
        if len(set(lista)) > 1:
            partes = []
            for tipo, linhas in sorted(onde[ticker].items()):
                mostra = ", ".join(linhas[:5]) + (f" e mais {len(linhas) - 5}" if len(linhas) > 5 else "")
                partes.append(f"{_ROTULO_TIPO_CURTO.get(tipo, tipo)} em {mostra}")
            avisos.append(f"{ticker}: tipo de ativo diferente entre linhas da planilha — "
                          f"{'; '.join(partes)}. Usado: {_ROTULO_TIPO_CURTO.get(escolhido, escolhido)}; confira.")
    return tipos, avisos


def normalizar_aba_resumo(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas esperadas: ticker, quantidade, data_inicio, e preco_medio OU
    valor_investido (pelo menos um dos dois)."""
    mapa = {}
    for col in df.columns:
        c = _normalizar_nome_coluna(col)
        if c in ("ticker", "ativo", "codigo", "papel"):
            mapa[col] = "ticker"
        elif c in ("quantidade", "qtd", "qtde", "quantity"):
            mapa[col] = "quantidade"
        elif c in ("preco medio", "pm", "preco medio r$", "preco", "preco entrada", "preco compra"):
            mapa[col] = "preco_medio"
        elif c in ("valor investido", "valor total", "valor aplicado", "total investido"):
            mapa[col] = "valor_investido"
        elif c in ("data inicio", "data", "data compra", "data aquisicao", "data entrada"):
            mapa[col] = "data_inicio"
    df_novo = df.rename(columns=mapa)
    faltando = [c for c in ("ticker", "quantidade", "data_inicio") if c not in df_novo.columns]
    if faltando:
        raise ValueError(f"Colunas obrigatórias não encontradas na aba Resumo: {faltando}.")
    if "preco_medio" not in df_novo.columns and "valor_investido" not in df_novo.columns:
        raise ValueError("A aba Resumo precisa ter 'preco_medio' OU 'valor_investido' preenchido.")
    for opcional in ("preco_medio", "valor_investido"):
        if opcional not in df_novo.columns:
            df_novo[opcional] = None
    col_tipo = _achar_coluna_tipo_ativo(df_novo, set(mapa) | set(mapa.values()))
    colunas = ["ticker", "quantidade", "preco_medio", "valor_investido", "data_inicio"]
    if col_tipo is not None:
        df_novo = df_novo.rename(columns={col_tipo: "tipo_ativo"})
        colunas.append("tipo_ativo")
    df_novo = df_novo[colunas].copy()
    for col in ("quantidade", "preco_medio", "valor_investido"):
        df_novo[col] = _converter_coluna(df_novo[col], ler_numero)
    df_novo["data_inicio"] = _converter_coluna(df_novo["data_inicio"], ler_data)
    return df_novo


def normalizar_aba_operacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Colunas esperadas: ticker, tipo (compra/venda), quantidade, preco, data."""
    mapa = {}
    for col in df.columns:
        c = _normalizar_nome_coluna(col)
        if c in ("ticker", "ativo", "codigo", "papel"):
            mapa[col] = "ticker"
        elif c in ("tipo", "operacao", "movimento", "tipo de operacao"):
            mapa[col] = "tipo"
        elif c in ("quantidade", "qtd", "qtde", "quantity"):
            mapa[col] = "quantidade"
        elif c in ("preco", "preco unitario", "valor", "valor unitario"):
            mapa[col] = "preco"
        elif c in ("data", "data operacao", "data da operacao"):
            mapa[col] = "data"
    df_novo = df.rename(columns=mapa)
    faltando = [c for c in ("ticker", "tipo", "quantidade", "preco", "data") if c not in df_novo.columns]
    if faltando:
        raise ValueError(f"Colunas obrigatórias não encontradas na aba Operações: {faltando}.")
    col_tipo = _achar_coluna_tipo_ativo(df_novo, set(mapa) | set(mapa.values()))
    colunas = ["ticker", "tipo", "quantidade", "preco", "data"]
    if col_tipo is not None:
        df_novo = df_novo.rename(columns={col_tipo: "tipo_ativo"})
        colunas.append("tipo_ativo")
    df_novo = df_novo[colunas].copy()
    for col in ("quantidade", "preco"):
        df_novo[col] = _converter_coluna(df_novo[col], ler_numero)
    df_novo["data"] = _converter_coluna(df_novo["data"], ler_data)
    return df_novo


def _construir_operacao_da_posicao_inicial(row) -> Operacao:
    quantidade = float(row["quantidade"])
    preco_medio = row.get("preco_medio")
    if preco_medio is None or (isinstance(preco_medio, float) and pd.isna(preco_medio)):
        valor_investido = row.get("valor_investido")
        if valor_investido is None or (isinstance(valor_investido, float) and pd.isna(valor_investido)):
            raise ValueError("informe preco_medio ou valor_investido na aba Resumo")
        preco_medio = float(valor_investido) / quantidade
    return Operacao(data=pd.Timestamp(row["data_inicio"]).date(), tipo="compra",
                     quantidade=quantidade, preco=float(preco_medio))


@dataclass
class LinhaCarteira:
    ticker: str
    moeda: str
    situacao: str  # 'Aberta', 'Encerrada' ou 'erro'
    origem: str
    avisos: list[str] = field(default_factory=list)
    quantidade_aberta: float | None = None
    preco_medio_atual: float | None = None
    preco_atual: float | None = None  # cotação de mercado usada no cálculo do ganho não realizado
    ganho_realizado: float | None = None
    ganho_nao_realizado: float | None = None
    renda_recebida: float | None = None
    ganho_total: float | None = None
    erro: str | None = None
    # desdobramento/grupamento conhecido pela fonte e não lançado na planilha
    avisos_eventos: list[str] = field(default_factory=list)
    # Ciclo da posição: cada vez que a quantidade zera, o ciclo fecha e a
    # compra seguinte abre outro (preço médio, ganho e proventos separados)
    ciclo: int = 1
    n_ciclos: int = 1
    ciclo_inicio: object = None  # date da primeira operação do ciclo
    ciclo_fim: object = None  # date da venda que zerou a posição (None se aberto)
    # custo de tudo o que foi comprado no ciclo (posição inicial, compras e custo
    # atribuído das bonificações): base da rentabilidade total, como no extrato
    custo_total_comprado: float | None = None


def interpretar_quantidade_operacao(tipo: str, valor) -> tuple[float | None, str | None]:
    """Quantidade de uma linha da aba Operações, ou (None, motivo) se inválida.

    - venda com quantidade negativa (formato de alguns extratos de corretora):
      aceita, como venda da quantidade em valor absoluto;
    - zero, vazio, texto ou compra com quantidade negativa: inválida."""
    try:
        q = float(valor)
    except (ValueError, TypeError):
        return None, f"quantidade ilegível ({valor!r})"
    if q != q or q == 0:  # NaN (célula vazia) ou zero
        return None, "quantidade vazia ou zero"
    if q < 0:
        if tipo == "venda":
            return -q, None
        return None, f"compra com quantidade negativa ({q:g})"
    return q, None


# Eventos societários aceitos na coluna "tipo" da aba Operações. A
# quantidade é sempre a DIFERENÇA de ações (positiva): as recebidas na
# bonificação/desdobramento, as que deixaram de existir no grupamento.
_TIPOS_OPERACAO = {
    "compra": "compra", "buy": "compra", "c": "compra",
    "venda": "venda", "sell": "venda", "v": "venda",
    "bonificacao": "bonificacao", "bonus": "bonificacao",
    "desdobramento": "desdobramento", "desdobro": "desdobramento", "split": "desdobramento",
    "grupamento": "grupamento", "agrupamento": "grupamento", "inplit": "grupamento",
    "reverse split": "grupamento",
    "restituicao": "restituicao", "restituicao de capital": "restituicao", "reducao de capital": "restituicao",
    "devolucao de capital": "restituicao", "amortizacao": "restituicao",
}
EVENTOS_SOCIETARIOS = ("bonificacao", "desdobramento", "grupamento")


def normalizar_tipo_operacao(valor) -> str | None:
    """'Compra', 'Bonificação', 'Desdobro'... -> tipo interno, ou None."""
    texto = _normalizar_nome_coluna(str(valor)).replace("_", " ").strip()
    return _TIPOS_OPERACAO.get(texto)


def aplicar_eventos_societarios(ops: list[dict]) -> list[dict]:
    """Converte a lista de operações (dicts data/tipo/quantidade/preco, já
    validados) para o "padrão de hoje", em que só existem compras e vendas:

    - desdobramento e grupamento mudam o número de ações sem mudar o custo
      total. As operações ANTERIORES ao evento são reescritas pelo fator
      (quantidade x fator, preço / fator) — o mesmo ajuste que as cotações
      históricas já trazem, o que mantém operações e histórico de preços na
      mesma escala. Custo total, ganho realizado e quantidade final não mudam;
    - restituição de capital (ou amortização de FII) fica como está, com
      quantidade 0 e o valor total devolvido em ``valor``: reduz o custo da
      posição sem mudar a quantidade (Receita Federal);
    - bonificação vira compra das ações recebidas pelo custo atribuído
      informado pela empresa (coluna preço; 0 se não houver), como manda a
      Receita Federal, marcada como evento (não conta como aumento na queda).

    Compra com preço 0 é tratada como bonificação. Levanta ValueError se o
    evento acontecer sem posição ou se o grupamento consumir a posição toda."""
    ordem = {"compra": 0, "venda": 1}  # no mesmo dia, o evento vem depois das negociações
    ops = sorted(ops, key=lambda o: (pd.Timestamp(o["data"]), ordem.get(o["tipo"], 2)))
    saida: list[dict] = []
    q = 0.0
    for op in ops:
        op = dict(op)
        tipo = op["tipo"]
        if tipo == "compra" and op["preco"] == 0:
            tipo = "bonificacao"
        if tipo in ("desdobramento", "grupamento"):
            data = pd.Timestamp(op["data"])
            if q <= 0:
                raise ValueError(f"{tipo} em {data:%d/%m/%Y} sem posição aberta")
            novo_q = q + op["quantidade"] if tipo == "desdobramento" else q - op["quantidade"]
            if novo_q <= 0:
                raise ValueError(f"grupamento em {data:%d/%m/%Y} de {op['quantidade']:g} ações, mas a "
                                 f"posição era de {q:g}")
            fator = novo_q / q
            for anterior in saida:
                anterior["quantidade"] *= fator
                anterior["preco"] /= fator
            q = novo_q
            continue
        if tipo == "bonificacao":
            if q <= 0:
                raise ValueError(f"bonificação em {pd.Timestamp(op['data']):%d/%m/%Y} sem posição aberta")
            op.update(tipo="compra", evento=True)
        if tipo == "restituicao":
            # devolve parte do capital: reduz o custo da posição, sem mudar a quantidade
            if q <= 0:
                raise ValueError(f"restituição de capital em {pd.Timestamp(op['data']):%d/%m/%Y} sem posição aberta")
            saida.append(op)
            continue
        if op["tipo"] == "venda":
            q -= op["quantidade"]
        else:
            q += op["quantidade"]
        saida.append(op)
    return saida


def dividir_em_ciclos(ops: list[dict]) -> list[list[dict]]:
    """Separa as operações de um ativo em ciclos de posição: quando uma
    venda zera a quantidade, o ciclo fecha, e a operação seguinte abre outro.
    Recomprar um ativo vendido por inteiro começa uma posição nova — com
    preço médio, ganho e proventos próprios —, em vez de misturar os números
    com os da posição encerrada (caso BBAS3: encerrada em 15/06/2026 e
    recomprada em 26/10/2026). Mesma ordem de ``aplicar_eventos_societarios``
    (no mesmo dia, compras, depois vendas, depois eventos)."""
    ordem = {"compra": 0, "venda": 1}
    ops = sorted(ops, key=lambda o: (pd.Timestamp(o["data"]), ordem.get(o["tipo"], 2)))
    ciclos: list[list[dict]] = []
    atual: list[dict] = []
    q = 0.0
    for op in ops:
        atual.append(op)
        if op["tipo"] in ("venda", "grupamento"):
            q -= op["quantidade"]
        else:
            q += op["quantidade"]
        if op["tipo"] == "venda" and q <= 1e-9:
            ciclos.append(atual)
            atual, q = [], 0.0
    if atual:
        ciclos.append(atual)
    return ciclos


def linhas_resumo_por_ticker(df_resumo: pd.DataFrame | None) -> dict[str, list]:
    """Linhas da aba Resumo agrupadas por ativo (pode haver mais de uma: a
    primeira compra de cada posição, quando o ativo foi vendido e recomprado)."""
    grupos: dict[str, list] = {}
    if df_resumo is not None:
        for _, row in df_resumo.iterrows():
            grupos.setdefault(normalizar_ticker(row["ticker"])[0], []).append(row)
    return grupos


def operacoes_do_ticker(row_resumo, grupo_operacoes: pd.DataFrame | None) -> tuple[list[dict], list[str], int]:
    """Operações válidas de um ativo (posição inicial da aba Resumo + aba
    Operações), já com os eventos societários aplicados. Devolve
    (operações, avisos sobre linhas ignoradas, nº de linhas aproveitadas)."""
    ops: list[dict] = []
    avisos: list[str] = []
    # A aba Resumo pode ter mais de uma linha do mesmo ativo: a primeira compra de
    # cada posição (caso BBAS3, 13/11/2026: 300 em 15/07/2025 e, depois de vender
    # tudo, 400 em 26/10/2026). Antes, só a última linha era lida.
    linhas_resumo = row_resumo if isinstance(row_resumo, list) else ([] if row_resumo is None else [row_resumo])
    for linha_resumo in linhas_resumo:
        try:
            op = _construir_operacao_da_posicao_inicial(linha_resumo)
            ops.append({"data": pd.Timestamp(op.data), "tipo": "compra",
                        "quantidade": float(op.quantidade), "preco": float(op.preco), "inicial": True})
        except (ValueError, TypeError) as e:
            avisos.append(f"posição inicial (aba Resumo) inválida — {e}")
    n = 0
    if grupo_operacoes is not None:
        for _, row in grupo_operacoes.iterrows():
            tipo = normalizar_tipo_operacao(row["tipo"])
            if tipo is None:
                avisos.append(f"tipo inválido {row['tipo']!r} numa operação (use compra, venda, "
                              f"bonificação, desdobramento, grupamento ou restituição de capital)")
                continue
            try:
                data_op = pd.Timestamp(row["data"])
                if pd.isna(data_op):
                    raise ValueError
                preco_bruto = row["preco"]
                if tipo in ("desdobramento", "grupamento"):
                    preco_op = 0.0  # não há preço: só muda o número de ações
                elif tipo == "bonificacao" and (preco_bruto is None or pd.isna(preco_bruto)):
                    preco_op = 0.0  # custo atribuído não informado
                else:
                    preco_op = float(preco_bruto)
            except (ValueError, TypeError):
                avisos.append(f"operação com data/preço ilegível (data={row['data']!r}) — linha ignorada")
                continue
            quantidade, motivo = interpretar_quantidade_operacao(
                "venda" if tipo == "grupamento" else tipo, row["quantidade"])
            if quantidade is None:
                avisos.append(f"{tipo} de {data_op:%d/%m/%Y} com {motivo} — linha ignorada")
                continue
            if preco_op < 0 or (preco_op == 0 and tipo in ("venda", "restituicao")) or preco_op != preco_op:
                avisos.append(f"{tipo} de {data_op:%d/%m/%Y} com preço inválido ({preco_bruto!r}) — linha ignorada")
                continue
            if tipo == "restituicao":
                # quantidade = ações que receberam; preço = valor devolvido por ação. Não muda a posição.
                ops.append({"data": data_op, "tipo": tipo, "quantidade": 0.0, "preco": 0.0,
                            "valor": quantidade * preco_op, "acoes": quantidade})
            else:
                ops.append({"data": data_op, "tipo": tipo, "quantidade": quantidade, "preco": preco_op})
            n += 1
    ops, avisos_venda = ajustar_residuos_de_venda(ops)
    return ops, avisos + avisos_venda, n


# Resíduo de fração (casos QQQ e IEF, 11/11/2026): a corretora mostra 2,91 cotas
# vendidas, mas as compras somam 2,90833 — ou um zero esquecido (1,0812 em vez
# de 1,08012). Venda que passa da posição, ou que deixa uma sobra, de até 0,01
# cota é tratada como venda da posição inteira; acima disso, o painel avisa.
RESIDUO_MAXIMO_VENDA = 0.01


def _fmt_qtd(q: float) -> str:
    return f"{q:,.5f}".rstrip("0").rstrip(".").replace(",", "X").replace(".", ",").replace("X", ".")


def ajustar_residuos_de_venda(ops: list[dict]) -> tuple[list[dict], list[str]]:
    """Percorre as operações na ordem do cálculo (no mesmo dia, compras,
    depois vendas, depois eventos) e, em cada venda:

    - se ela passa da posição ou deixa uma sobra de até ``RESIDUO_MAXIMO_VENDA``
      cota, a quantidade vendida vira exatamente a posição (a posição fecha) e
      um aviso diz o que foi ajustado;
    - se passa da posição por mais que isso, só avisa — o cálculo do ativo
      falha, e o aviso diz qual linha conferir, em vez de colunas em branco.

    Não altera a planilha; as operações devolvidas são cópias."""
    ordem = {"compra": 0, "venda": 1}
    indices = sorted(range(len(ops)), key=lambda i: (pd.Timestamp(ops[i]["data"]), ordem.get(ops[i]["tipo"], 2)))
    saida = [dict(o) for o in ops]
    avisos: list[str] = []
    q = 0.0
    for i in indices:
        op = saida[i]
        tipo = op["tipo"]
        if tipo == "venda":
            restante = q - op["quantidade"]
            data = pd.Timestamp(op["data"])
            if q > 0 and abs(restante) <= RESIDUO_MAXIMO_VENDA and abs(restante) > 1e-9:
                avisos.append(f"venda de {_fmt_qtd(op['quantidade'])} em {data:%d/%m/%Y} considerada como venda da "
                              f"posição inteira ({_fmt_qtd(q)}): a diferença de {_fmt_qtd(abs(restante))} é resíduo "
                              f"de fração. Se quiser, corrija a quantidade na planilha.")
                op["quantidade"] = q
                restante = 0.0
            elif restante < -RESIDUO_MAXIMO_VENDA:
                avisos.append(f"venda de {_fmt_qtd(op['quantidade'])} em {data:%d/%m/%Y} maior que a posição de "
                              f"{_fmt_qtd(max(q, 0.0))} nessa data — confira a quantidade dessa venda e as compras "
                              f"anteriores na planilha. Sem a correção, o resultado deste ativo não é calculado.")
            q = restante
        elif tipo == "grupamento":
            q -= op["quantidade"]
        else:
            q += op["quantidade"]
    return saida, avisos



def _fator_redondo(fator: float) -> float:
    """10.3 -> 10; 0.098 -> 0.1; 1.1 fica 1.1 (bonificação)."""
    if fator >= 1.5:
        return float(round(fator))
    if fator <= 1 / 1.5:
        return 1 / round(1 / fator)
    return round(fator, 2)


def detectar_saltos_de_patamar(precos: pd.Series, janela: int = 10, fator_minimo: float = 3.0) -> list[tuple]:
    """Mudanças de escala de um dia para o outro no histórico de preços (mesmo
    critério da limpeza em tecnicos.py): sinal de desdobramento ou grupamento
    que a fonte não ajustou. Devolve [(data, fator)], com fator = ações novas
    por ação antiga (10 = desdobramento de 1 para 10)."""
    import numpy as np
    p = precos.dropna()
    if getattr(p.index, "tz", None) is not None:
        p = p.copy()
        p.index = p.index.tz_localize(None)
    if len(p) < 2 * janela:
        return []
    antes = p.rolling(janela).median().shift(1)
    depois = p[::-1].rolling(janela).median()[::-1]
    razao = (antes / depois).values
    marcados = np.where((razao >= fator_minimo) | (razao <= 1 / fator_minimo))[0]
    saltos, grupo = [], []
    for i in marcados:
        if grupo and i != grupo[-1] + 1:
            saltos.append(grupo)
            grupo = []
        grupo.append(i)
    if grupo:
        saltos.append(grupo)
    eventos = []
    for g in saltos:
        # dia do evento: o maior salto de um pregão para o seguinte dentro do trecho
        vals = p.values
        i = max(g, key=lambda k: abs(np.log(vals[k] / vals[k - 1])) if k > 0 else 0.0)
        eventos.append((pd.Timestamp(p.index[i]), _fator_redondo(float(razao[i]))))
    return eventos


def verificar_eventos_nao_registrados(ops: list[dict], eventos_fonte=None, precos: pd.Series | None = None,
                                      tolerancia_dias: int = 15) -> list[str]:
    """Compara os desdobramentos/grupamentos conhecidos pela fonte de mercado
    (lista de eventos e saltos de patamar no histórico de preços) com os
    eventos lançados na planilha. Para cada evento ocorrido com a posição
    aberta e sem lançamento próximo na planilha, devolve um aviso com a linha
    a lançar. `ops` são as operações ANTES de aplicar os eventos (como saem de
    `operacoes_do_ticker`). Não altera nada: a planilha é do usuário, e a
    fonte pode errar."""
    candidatos: list[tuple] = []
    if eventos_fonte is not None and len(eventos_fonte):
        for data, fator in eventos_fonte.items():
            data = pd.Timestamp(data)
            if data.tzinfo is not None:
                data = data.tz_localize(None)
            if fator and float(fator) > 0 and abs(float(fator) - 1) > 1e-9:
                candidatos.append((data.normalize(), float(fator)))
    if precos is not None and len(precos):
        for data, fator in detectar_saltos_de_patamar(precos):
            if not any(abs((data - d).days) <= tolerancia_dias for d, _ in candidatos):
                candidatos.append((data.normalize(), fator))
    if not candidatos or not ops:
        return []
    lancados = [pd.Timestamp(o["data"]) for o in ops
                if o["tipo"] in EVENTOS_SOCIETARIOS or (o["tipo"] == "compra" and o["preco"] == 0)]
    avisos = []
    for data, fator in sorted(candidatos):
        q = 0.0
        for o in ops:
            if pd.Timestamp(o["data"]) >= data:
                continue
            sinal = -1 if o["tipo"] in ("venda", "grupamento") else 1
            q += sinal * o["quantidade"]
        if q <= 0 or any(abs((data - d).days) <= tolerancia_dias for d in lancados):
            continue
        if fator > 1:
            delta = q * (fator - 1)
            if fator >= 1.5:
                nome, tipo = f"desdobramento de 1 para {fator:g}", "desdobramento"
            else:
                nome, tipo = f"bonificação de {(fator - 1) * 100:.0f}%", "bonificação"
        else:
            delta = q * (1 - fator)
            nome, tipo = f"grupamento de {1 / fator:g} para 1", "grupamento"
        avisos.append(
            f"{nome} em {data:%d/%m/%Y} (fonte de mercado) não está registrado na planilha. Com {q:g} cotas antes "
            f"do evento, lance na aba Operações: tipo \"{tipo}\", quantidade {round(delta, 4):g}, data "
            f"{data:%d/%m/%Y}"
            + (" e, no preço, o custo atribuído informado pela empresa (ou 0)" if tipo == "bonificação" else "")
            + ". Se a quantidade da planilha já é a posterior ao evento, ignore este aviso.")
    return avisos


def verificar_evento_contado_duas_vezes(ops: list[dict], precos: pd.Series | None) -> list[str]:
    """Desdobramento (ou grupamento) lançado sobre operações que JÁ estão na
    escala nova (caso KNSC11, 13/11/2026: posição inicial de 300 cotas a
    R$ 8,58, já depois do desdobramento de 1 para 10, mais a linha
    "Desdobramento" de 270 — a planilha contava o evento duas vezes).

    As cotações do Yahoo vêm ajustadas pelos desdobramentos, na escala de
    hoje. Se as compras anteriores ao evento estão na escala ANTIGA, o preço
    delas fica perto de (cotação ajustada x fator); se estão perto da própria
    cotação ajustada, já foram lançadas na escala nova e o evento sobra.
    `ops` são as operações ANTES de aplicar os eventos. Só avisa."""
    if precos is None or len(precos) == 0 or not ops:
        return []
    p = precos.dropna()
    if getattr(p.index, "tz", None) is not None:
        p = p.copy()
        p.index = p.index.tz_localize(None)
    # cotação SEM ajuste (salto de patamar no histórico, caso RBVA11): a comparação não vale
    saltos = [d for d, _ in detectar_saltos_de_patamar(p)]
    ordem = {"compra": 0, "venda": 1}
    ops = sorted(ops, key=lambda o: (pd.Timestamp(o["data"]), ordem.get(o["tipo"], 2)))
    avisos = []
    q = 0.0
    for k, op in enumerate(ops):
        tipo = op["tipo"]
        if tipo in ("desdobramento", "grupamento") and q > 0:
            novo_q = q + op["quantidade"] if tipo == "desdobramento" else q - op["quantidade"]
            fator = novo_q / q if novo_q > 0 else 0
            sem_ajuste = any(abs((pd.Timestamp(op["data"]) - d).days) <= 15 for d in saltos)
            if (fator >= 1.5 or 0 < fator <= 1 / 1.5) and not sem_ajuste:
                razoes = []
                for ant in ops[:k]:
                    if ant["tipo"] != "compra" or not ant["preco"]:
                        continue
                    d = pd.Timestamp(ant["data"])
                    janela = p[(p.index >= d - pd.Timedelta(days=7)) & (p.index <= d + pd.Timedelta(days=7))]
                    if len(janela):
                        razoes.append(ant["preco"] / float(janela.median()))
                if razoes:
                    r = float(pd.Series(razoes).median())
                    # escala nova: preço ~ cotação ajustada; escala antiga: preço ~ cotação x fator
                    if abs(math.log(r)) < abs(math.log(r / fator)):
                        data = pd.Timestamp(op["data"])
                        avisos.append(
                            f"{tipo} de {data:%d/%m/%Y} parece contado duas vezes: as compras anteriores já estão "
                            f"na escala de depois do evento (preços perto da cotação ajustada da época). Apague a "
                            f"linha do {tipo} ou lance essas compras com a quantidade e o preço de antes do evento.")
            q = novo_q
            continue
        q += -op["quantidade"] if tipo in ("venda",) else op["quantidade"]
    return avisos


def processar_carteira_combinada(
    df_resumo: pd.DataFrame | None,
    df_operacoes: pd.DataFrame | None,
    fonte,
    periodo: str = "5y",
) -> list[LinhaCarteira]:
    """Uma ``LinhaCarteira`` por ativo, combinando a posição inicial (aba
    Resumo, quando existir) com as movimentações (aba Operações, quando
    existirem). ``fonte`` precisa expor ``baixar_precos(ticker, periodo)``
    e ``baixar_dividendos(ticker)`` (mesmo protocolo de ``fontes.yahoo``,
    usado em ``carteira.analisar_ativo``) — sem I/O de rede direto aqui,
    o que mantém esta função testável com fonte falsa."""
    tickers_resumo = linhas_resumo_por_ticker(df_resumo)

    tickers_operacoes: dict[str, pd.DataFrame] = {}
    if df_operacoes is not None and not df_operacoes.empty:
        tickers_normalizados = df_operacoes["ticker"].apply(lambda t: normalizar_ticker(t)[0])
        for ticker, grupo in df_operacoes.groupby(tickers_normalizados):
            tickers_operacoes[ticker] = grupo

    todos_tickers = sorted(set(tickers_resumo) | set(tickers_operacoes))
    linhas: list[LinhaCarteira] = []

    for ticker in todos_tickers:
        moeda = "R$" if ticker.endswith(".SA") else "US$"
        ops_brutas, avisos, _ = operacoes_do_ticker(
            tickers_resumo.get(ticker), tickers_operacoes.get(ticker))
        if not ops_brutas:
            linhas.append(LinhaCarteira(ticker=ticker, moeda=moeda, situacao="erro",
                                         origem="", avisos=avisos,
                                         erro="nenhuma posição/operação válida"))
            continue

        try:
            serie_precos = fonte.baixar_precos(ticker, periodo)
            preco_atual = float(serie_precos.iloc[-1])
        except Exception:
            serie_precos, preco_atual = None, None
        try:
            eventos_fonte = fonte.baixar_eventos(ticker) if hasattr(fonte, "baixar_eventos") else None
        except Exception:
            eventos_fonte = None
        avisos_eventos = (verificar_eventos_nao_registrados(ops_brutas, eventos_fonte, serie_precos)
                          + verificar_evento_contado_duas_vezes(ops_brutas, serie_precos))
        try:
            divs = fonte.baixar_dividendos(ticker)
        except Exception:
            divs = pd.Series(dtype=float)

        ciclos = dividir_em_ciclos(ops_brutas)
        for n, ciclo in enumerate(ciclos, 1):
            ultimo = n == len(ciclos)
            # avisos da planilha e de eventos vão só no ciclo atual (sem repetir)
            avisos_ciclo = avisos if ultimo else []
            base = dict(ticker=ticker, moeda=moeda, origem="", ciclo=n, n_ciclos=len(ciclos),
                        ciclo_inicio=pd.Timestamp(ciclo[0]["data"]).date())
            try:
                ops = aplicar_eventos_societarios(ciclo)
                operacoes = [Operacao(data=o["data"].date(), tipo=o["tipo"], quantidade=o["quantidade"],
                                      preco=o["preco"], valor=o.get("valor", 0.0)) for o in ops]
                r = avaliar_operacoes(operacoes, preco_atual=preco_atual, dividendos=divs)
            except ValueError as e:
                linhas.append(LinhaCarteira(**base, situacao="erro", avisos=avisos_ciclo, erro=str(e)))
                continue

            situacao = "Aberta" if r.quantidade_aberta > 0 else "Encerrada"
            origem = []
            if any(o.get("inicial") for o in ciclo):
                origem.append("posição inicial")
            n_lancadas = sum(1 for o in ciclo if not o.get("inicial"))
            if n_lancadas:
                origem.append(f"{n_lancadas} operação(ões)")
            base["origem"] = " + ".join(origem)
            linhas.append(LinhaCarteira(
                **base, situacao=situacao, avisos=avisos_ciclo,
                avisos_eventos=avisos_eventos if ultimo else [],
                ciclo_fim=None if r.quantidade_aberta > 0 else pd.Timestamp(ciclo[-1]["data"]).date(),
                quantidade_aberta=r.quantidade_aberta, preco_medio_atual=r.preco_medio_aberto,
                preco_atual=preco_atual,
                custo_total_comprado=sum(o["quantidade"] * o["preco"] for o in ops if o["tipo"] == "compra"),
                ganho_realizado=r.ganho_realizado, ganho_nao_realizado=r.ganho_nao_realizado,
                renda_recebida=r.renda_recebida, ganho_total=r.ganho_total,
            ))

    return linhas


# Nomes aceitos para as duas abas. Os nomes alternativos vieram da validação
# com o usuário-piloto: "Resumo" foi lido como "posição atual", quando é o
# ponto de partida (a primeira compra ou a posição numa data de início).
NOMES_ABA_RESUMO = ["Resumo", "Resumo da carteira", "Posicao", "Posição", "Posição inicial",
                    "1ª compra", "1a compra", "1º compra", "1o compra", "Primeira compra"]
NOMES_ABA_OPERACOES = ["Operações", "Operacoes", "Movimentações", "Movimentacoes",
                       "Compras e vendas posteriores"]


def _normalizar_nome_aba(nome: str) -> str:
    """Como os nomes de coluna, e também: ª/º viram a/o e espaços repetidos somem."""
    texto = _normalizar_nome_coluna(str(nome)).replace("ª", "a").replace("º", "o").replace(".", "")
    return " ".join(texto.split())


def achar_aba(abas: dict[str, pd.DataFrame], nomes_possiveis: list[str]) -> pd.DataFrame | None:
    """Procura uma aba pelo nome, tolerando maiúsculas/minúsculas, acento,
    ª/º e espaços a mais."""
    alvo = {_normalizar_nome_aba(n) for n in nomes_possiveis}
    for nome_real, df in abas.items():
        if _normalizar_nome_aba(nome_real) in alvo:
            return df
    return None


@dataclass
class LinhaDashboardAtivo:
    """Uma linha do dashboard da carteira: posição inicial, compras e
    vendas feitas depois, posição final, ganho e rentabilidade — tudo
    separado por ativo, pra dar uma visão de extrato completo (Seção 4.2
    do Relatório: "dashboard com dados da carteira, por ativo"). Também
    carrega mercado/tipo/situação, usados pra agrupar a exibição (B3 antes
    de EUA, por tipo de ativo, ativas separadas de encerradas)."""
    ticker: str
    moeda: str
    mercado: str = "B3"  # "B3" ou "EUA"
    ciclo: int = 1  # ciclo da posição (ver ``dividir_em_ciclos``)
    n_ciclos: int = 1
    rotulo: str = ""  # ticker como aparece no extrato (com o período, se houver mais de um ciclo)
    tipo_grupo: str = "Ações"  # "Ações", "FIIs" ou "ETF" — agrupamento amplo p/ exibição
    situacao: str = "Ativa"  # "Ativa" ou "Encerrada"
    saldo_inicial_valor: float | None = None
    saldo_inicial_data: object = None  # date ou None, se o ativo não tiver aba Resumo
    qtde_inicial: float | None = None
    preco_medio: float | None = None  # posição aberta: custo médio da posição (o mesmo dos cards); encerrada: de tudo que foi comprado
    compras_valor: float = 0.0
    compras_quantidade: float = 0.0
    vendas_valor: float = 0.0
    vendas_quantidade: float = 0.0
    # bonificação/desdobramento (+) e grupamento (−): muda a quantidade sem ser compra ou venda
    eventos_quantidade: float = 0.0
    eventos_custo: float = 0.0  # custo atribuído das bonificações (Receita Federal)
    saldo_final_valor: float | None = None
    saldo_final_qtde: float | None = None
    saldo_final_data: object = None  # date da análise, ou None se ainda não foi calculado
    preco_final: float | None = None
    ganho_realizado: float | None = None
    ganho_nao_realizado: float | None = None
    renda_recebida: float | None = None
    rotulo_renda: str = "Dividendos/JCP"  # ou "Rendimentos", se FII
    rentabilidade_total: float | None = None
    rentabilidade_pct: float | None = None


_TIPO_PARA_GRUPO = {
    "acao": "Ações", "acao_us": "Ações",
    "fii": "FIIs",
    "etf_br": "ETF", "etf_us": "ETF",
}


def construir_dashboard_por_ativo(
    df_resumo: pd.DataFrame | None,
    df_operacoes: pd.DataFrame | None,
    linhas_ganho: "list[LinhaCarteira] | None" = None,
    tipos: dict[str, str] | None = None,
    data_analise=None,
) -> list[LinhaDashboardAtivo]:
    """Monta o dashboard por ativo, combinando as mesmas duas abas usadas em
    ``processar_carteira_combinada`` — mas aqui SEPARANDO posição inicial de
    compras/vendas feitas depois (em vez de tratar tudo como um extrato
    fundido), porque o dashboard quer mostrar cada etapa isolada. Saldo
    final e renda recebida só aparecem se ``linhas_ganho`` for informado
    (resultado já calculado de ``processar_carteira_combinada``) — sem
    isso, o dashboard mostra só o que dá pra saber direto da planilha, sem
    precisar de preço de mercado ao vivo.

    Custo médio ponderado (mesmo método usado pela Receita Federal): uma
    venda parcial não separa a posição em "lote aberto" e "lote fechado"
    — o ativo aparece numa linha só, em "Ativa", com o ganho já realizado
    daquela venda somado ao ganho não realizado do que sobrou."""
    tipos = tipos or {}
    linhas_ganho_por_chave = {(l.ticker, getattr(l, "ciclo", 1)): l for l in (linhas_ganho or [])}

    tickers_resumo = linhas_resumo_por_ticker(df_resumo)

    tickers_operacoes: dict[str, pd.DataFrame] = {}
    if df_operacoes is not None and not df_operacoes.empty:
        tickers_normalizados = df_operacoes["ticker"].apply(lambda t: normalizar_ticker(t)[0])
        for ticker, grupo in df_operacoes.groupby(tickers_normalizados):
            tickers_operacoes[ticker] = grupo

    todos_tickers = sorted(set(tickers_resumo) | set(tickers_operacoes))
    linhas: list[LinhaDashboardAtivo] = []

    for ticker in todos_tickers:
        moeda = "R$" if ticker.endswith(".SA") else "US$"
        tipo_ativo = tipos.get(ticker)
        # mesmas operações válidas do cálculo de ganho (linhas ilegíveis ficam
        # de fora e são avisadas), separadas em ciclos de posição
        ops, _, _ = operacoes_do_ticker(tickers_resumo.get(ticker), tickers_operacoes.get(ticker))
        ciclos = dividir_em_ciclos(ops) if ops else [[]]
        for n, ciclo in enumerate(ciclos, 1):
            linha = LinhaDashboardAtivo(
                ticker=ticker, moeda=moeda, ciclo=n, n_ciclos=len(ciclos), rotulo=ticker,
                mercado="B3" if ticker.endswith(".SA") else "EUA",
                tipo_grupo=_TIPO_PARA_GRUPO.get(tipo_ativo, "Ações"),
                rotulo_renda="Rendimentos" if tipo_ativo == "fii" else "Dividendos/JCP",
            )
            for op in ciclo:
                q, preco, tipo = op["quantidade"], op["preco"], op["tipo"]
                if op.get("inicial"):
                    linha.qtde_inicial = (linha.qtde_inicial or 0.0) + q
                    linha.saldo_inicial_valor = (linha.saldo_inicial_valor or 0.0) + q * preco
                    if linha.saldo_inicial_data is None:
                        linha.saldo_inicial_data = pd.Timestamp(op["data"]).date()
                elif tipo == "desdobramento":
                    linha.eventos_quantidade += q
                elif tipo == "grupamento":
                    linha.eventos_quantidade -= q
                elif tipo == "bonificacao" or (tipo == "compra" and preco == 0):
                    linha.eventos_quantidade += q
                    linha.eventos_custo += q * preco
                elif tipo == "compra":
                    linha.compras_quantidade += q
                    linha.compras_valor += q * preco
                elif tipo == "venda":
                    linha.vendas_quantidade += q
                    linha.vendas_valor += q * preco

            # Custo médio ponderado de TUDO que foi comprado no ciclo (posição
            # inicial + compras + custo atribuído das bonificações); a posição
            # aberta usa abaixo o mesmo preço médio dos cards.
            qtde_total_comprada = (linha.qtde_inicial or 0.0) + linha.compras_quantidade + linha.eventos_quantidade
            valor_total_comprado = (linha.saldo_inicial_valor or 0.0) + linha.compras_valor + linha.eventos_custo
            if qtde_total_comprada > 0:
                linha.preco_medio = valor_total_comprado / qtde_total_comprada

            resultado_ganho = linhas_ganho_por_chave.get((ticker, n))
            if resultado_ganho is not None and resultado_ganho.situacao != "erro":
                linha.situacao = "Ativa" if resultado_ganho.quantidade_aberta else "Encerrada"
                linha.saldo_final_qtde = resultado_ganho.quantidade_aberta
                linha.preco_final = resultado_ganho.preco_atual
                if resultado_ganho.quantidade_aberta and resultado_ganho.preco_atual is not None:
                    linha.saldo_final_valor = resultado_ganho.quantidade_aberta * resultado_ganho.preco_atual
                    linha.saldo_final_data = data_analise
                elif not resultado_ganho.quantidade_aberta:
                    linha.saldo_final_data = getattr(resultado_ganho, "ciclo_fim", None)
                if resultado_ganho.quantidade_aberta and resultado_ganho.preco_medio_atual is not None:
                    linha.preco_medio = resultado_ganho.preco_medio_atual
                linha.ganho_realizado = resultado_ganho.ganho_realizado
                linha.ganho_nao_realizado = resultado_ganho.ganho_nao_realizado
                linha.renda_recebida = resultado_ganho.renda_recebida

                partes_rentabilidade = [
                    v for v in (resultado_ganho.ganho_realizado, resultado_ganho.ganho_nao_realizado,
                                resultado_ganho.renda_recebida) if v is not None
                ]
                if partes_rentabilidade:
                    linha.rentabilidade_total = sum(partes_rentabilidade)
                    if valor_total_comprado > 0:
                        linha.rentabilidade_pct = linha.rentabilidade_total / valor_total_comprado
            else:
                # Sem linhas_ganho ainda (usuário não clicou "Analisar carteira") —
                # só dá pra saber se está aberta olhando compra vs. venda acumulada.
                qtde_liquida = qtde_total_comprada - linha.vendas_quantidade
                linha.situacao = "Ativa" if qtde_liquida > 1e-9 else "Encerrada"

            if len(ciclos) > 1 and ciclo:
                inicio = pd.Timestamp(ciclo[0]["data"])
                if linha.situacao == "Encerrada":
                    linha.rotulo = f"{ticker} · até {pd.Timestamp(ciclo[-1]['data']):%d/%m/%Y}"
                else:
                    linha.rotulo = f"{ticker} · desde {inicio:%d/%m/%Y}"
            linhas.append(linha)

    return linhas


def problema_no_formato(conteudo: bytes, nome: str | None = "") -> str | None:
    """None se o arquivo parece um Excel .xlsx; senão, uma mensagem curta do que
    fazer. O campo de envio aceita qualquer arquivo porque, no celular, o filtro
    por extensão bloqueia .xlsx vindos do Google Drive; a conferência é aqui."""
    nome = (nome or "").lower()
    if conteudo[:4] == b"PK\x03\x04":  # .xlsx é um zip
        return None
    if conteudo[:4] == b"\xd0\xcf\x11\xe0":
        return ("Este é um Excel antigo (.xls). Abra no Excel ou nas Planilhas Google e salve como .xlsx "
                "(Pasta de Trabalho do Excel).")
    if nome.endswith(".gsheet") or b"docs.google.com" in conteudo[:2000]:
        return ("Este é um atalho de uma Planilha Google, não o arquivo. No app Planilhas, use Compartilhar e "
                "exportar → Salvar como Excel (.xlsx), ou no computador Arquivo → Fazer download → Microsoft Excel "
                "(.xlsx), e envie o arquivo gerado.")
    if nome.endswith((".csv", ".txt")):
        return "Arquivo de texto (CSV). Abra no Excel ou nas Planilhas Google e salve como .xlsx."
    return "O arquivo não é uma planilha Excel (.xlsx). Envie a planilha no formato .xlsx."
