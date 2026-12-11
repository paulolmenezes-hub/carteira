"""Fundamentos de FIIs via Fundamentus (fundamentus.com.br) — complementa o
Yahoo Finance (``fontes/yahoo.py``), que não fornece de forma confiável
P/VP, Dividend Yield ou dados operacionais de FIIs (vacância, cap rate,
segmento, número de imóveis). Ver Seção 3.2.2 do Relatório do Projeto Final
de Curso ("fontes de dados de mercado").

Divisão de responsabilidades entre as duas fontes, para FIIs:

- **Yahoo Finance** continua responsável por: histórico de preços
  (indicadores técnicos) e histórico de proventos pagos (usado em
  ``ganhos.py`` e no cálculo de yield a partir do histórico real).
- **Fundamentus** passa a ser responsável por: P/VP e Dividend Yield
  (substituindo o campo ``priceToBook`` do Yahoo, pouco confiável para
  FIIs), além de dados que o Yahoo simplesmente não tem — Segmento, FFO
  Yield, Vacância Média, Cap Rate, Número de imóveis.

Não é uma API oficial — é uma tabela HTML pública, tratada como scraping,
com as mesmas cautelas já documentadas no projeto (fonte de terceiro,
layout pode mudar, cotação vem com atraso — adequado para triagem
fundamentalista, não para decisão intradiária). Se a busca falhar (rede
indisponível, ticker não encontrado, mudança de layout), a função devolve
``None`` e quem chama deve cair de volta no valor do Yahoo Finance — a
mesma filosofia de robustez já usada no resto do pacote (Seção 6 do Manual
Técnico).
"""
from __future__ import annotations

import io
import re
import threading
import urllib.request
from dataclasses import dataclass

import pandas as pd

URL_FII_RESULTADO = "https://www.fundamentus.com.br/fii_resultado.php"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


@dataclass
class FundamentosFII:
    ticker: str
    segmento: str
    cotacao: float
    ffo_yield: float | None
    dividend_yield: float | None
    pvp: float | None
    valor_mercado: float | None
    liquidez: float | None
    qtd_imoveis: int | None
    cap_rate: float | None
    vacancia_media: float | None


def _parse_numero_br(texto) -> float | None:
    """Converte um número no formato brasileiro (ex: '1.234,56' ou '10,80%')
    para float. Também aceita valores que o pandas já converteu para
    float/int (algumas colunas do Fundamentus são auto-convertidas pelo
    pd.read_html, outras não, dependendo de terem '%' misturado) — nesse
    caso, o valor já está correto e não deve ser reprocessado como string.
    Devolve None se o valor estiver vazio ou não for numérico."""
    if texto is None:
        return None
    if isinstance(texto, (int, float)):
        if isinstance(texto, float) and pd.isna(texto):
            return None
        return float(texto)
    t = str(texto).strip()
    if not t or t in ("-", "N/A", "nan"):
        return None
    eh_percentual = t.endswith("%")
    t = t.rstrip("%").strip()
    t = t.replace(".", "").replace(",", ".")
    try:
        valor = float(t)
    except ValueError:
        return None
    return valor / 100 if eh_percentual else valor


def _ler_tabela_como_texto(html: str) -> pd.DataFrame:
    """Lê a primeira tabela do HTML mantendo TODAS as células como texto,
    no formato brasileiro original, para que a conversão fique inteira a
    cargo de ``_parse_numero_br``.

    Motivo (regressão encontrada na Sprint 3): com ``thousands='.'`` e
    ``decimal=','``, o pandas convertia '0,45' em '0.45' mas mantinha o
    valor como texto quando a coluna tinha algum '-' (bancos, em dívida
    bruta/patrimônio e liquidez corrente) — e o parser brasileiro removia o
    ponto como se fosse milhar, lendo 45 em vez de 0,45. Sem parâmetros, o
    pandas também leria '900.000' (milhar) como 900,0. Forçar texto em todas
    as colunas (duas leituras: a primeira só para contar as colunas) elimina
    as duas situações."""
    n_colunas = len(pd.read_html(io.StringIO(html))[0].columns)
    return pd.read_html(io.StringIO(html), thousands=None,  # padrão do pandas é thousands=","
                        converters={i: str for i in range(n_colunas)})[0]


def _baixar_html_fii_resultado() -> str:
    """Baixa o HTML bruto da tabela de FIIs do Fundamentus. Precisa de um
    User-Agent de navegador — sem isso, o site pode recusar ou degradar a
    resposta (comportamento comum de sites que bloqueiam scraping ingênuo)."""
    req = urllib.request.Request(URL_FII_RESULTADO, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        bruto = resp.read()
    return bruto.decode("latin-1")  # Fundamentus publica em ISO-8859-1, não UTF-8


def buscar_todos_fiis_fundamentus() -> dict[str, FundamentosFII]:
    """Busca a tabela completa de FIIs do Fundamentus de uma vez (uma
    chamada de rede para ~500+ fundos, bem mais eficiente do que uma
    chamada por ticker) e devolve um dict {ticker: FundamentosFII}.

    Levanta a exceção original se a rede falhar ou o layout mudar demais
    para ser reconhecido — quem chama decide como tratar (ver
    ``buscar_fundamentos_fii``, que já aplica esse tratamento com fallback
    silencioso)."""
    html = _baixar_html_fii_resultado()
    df = _ler_tabela_como_texto(html)  # ver docstring: evita conversões automáticas do pandas

    # Normaliza nomes de coluna (o Fundamentus não muda muito, mas por
    # segurança comparamos por prefixo em minúsculas, não pelo nome exato)
    colunas = {c: str(c).strip().lower() for c in df.columns}

    def achar_coluna(*pistas: str) -> str | None:
        for col, nome in colunas.items():
            if any(p in nome for p in pistas):
                return col
        return None

    col_papel = achar_coluna("papel")
    col_segmento = achar_coluna("segmento")
    col_cotacao = achar_coluna("cota")
    col_ffo = achar_coluna("ffo")
    col_dy = achar_coluna("dividend")
    col_pvp = achar_coluna("p/vp", "pvp")
    col_valor_mercado = achar_coluna("valor de mercado")
    col_liquidez = achar_coluna("liquidez")
    col_qtd_imoveis = achar_coluna("qtd de im", "imóveis", "imoveis")
    col_cap_rate = achar_coluna("cap rate")
    col_vacancia = achar_coluna("vac")

    resultado: dict[str, FundamentosFII] = {}
    for _, linha in df.iterrows():
        ticker_bruto = linha.get(col_papel)
        if ticker_bruto is None or (isinstance(ticker_bruto, float) and pd.isna(ticker_bruto)):
            continue
        ticker = re.sub(r"\s+", "", str(ticker_bruto)).upper()
        if not ticker:
            continue

        def num(col):
            return _parse_numero_br(linha.get(col)) if col else None

        resultado[ticker] = FundamentosFII(
            ticker=ticker,
            segmento=str(linha.get(col_segmento, "")).strip() if col_segmento else "",
            cotacao=num(col_cotacao) or 0.0,
            ffo_yield=num(col_ffo),
            dividend_yield=num(col_dy),
            pvp=num(col_pvp),
            valor_mercado=num(col_valor_mercado),
            liquidez=num(col_liquidez),
            qtd_imoveis=int(num(col_qtd_imoveis)) if num(col_qtd_imoveis) is not None else None,
            cap_rate=num(col_cap_rate),
            vacancia_media=num(col_vacancia),
        )
    return resultado


# Cache em memória do processo (evita repetir a chamada de ~500 FIIs várias
# vezes na mesma sessão — diferente do cache SQLite de fontes/cache.py, que é
# por ticker; aqui o "recurso" é a tabela inteira, então cacheamos ela toda)
_cache_tabela_completa: dict[str, FundamentosFII] | None = None


def buscar_fundamentos_fii(ticker: str) -> FundamentosFII | None:
    """Busca os fundamentos de um FII específico. Usa cache em memória da
    tabela completa (primeira chamada busca tudo; chamadas seguintes na
    mesma sessão são instantâneas). Devolve None em caso de falha de rede
    ou se o ticker não for encontrado — quem chama deve cair de volta no
    Yahoo Finance nesse caso, sem quebrar o restante da análise."""
    global _cache_tabela_completa
    ticker_normalizado = re.sub(r"\.SA$", "", ticker.strip().upper())
    try:
        if _cache_tabela_completa is None:
            _cache_tabela_completa = buscar_todos_fiis_fundamentus()
        return _cache_tabela_completa.get(ticker_normalizado)
    except Exception:
        return None


# =============================================================================
# AÇÕES B3 — extensão da mesma fonte para a base original do Fundamentus
# (mais consolidada que a de FIIs). Não cobre ETFs (não são empresas com
# balanço patrimonial próprio) nem ações negociadas nos Estados Unidos
# (cobertura do Fundamentus restrita à B3) — ver Seção 3.2.2 do Relatório.
# =============================================================================

URL_ACAO_RESULTADO = "https://www.fundamentus.com.br/resultado.php"


@dataclass
class FundamentosAcao:
    ticker: str
    cotacao: float
    pl: float | None
    pvp: float | None
    roe: float | None
    roic: float | None
    margem_liquida: float | None
    divida_bruta_patrimonio: float | None
    liquidez_corrente: float | None
    ev_ebitda: float | None = None
    margem_liquida_pct: float | None = None  # (mantido por compatibilidade: margem_liquida já existe)
    crescimento_receita_5a: float | None = None


def _achar_coluna(colunas: dict[str, str], *pistas: str) -> str | None:
    """Localiza uma coluna por substring, tolerando acento (as tabelas de
    ações do Fundamentus têm nomes como 'Mrg. Líq.' e 'Dív.Brut/ Patrim.')."""
    def normalizar(s: str) -> str:
        s = s.lower()
        for de, para in (("í", "i"), ("î", "i"), ("ó", "o"), ("ô", "o"), ("á", "a"), ("â", "a"), ("ã", "a")):
            s = s.replace(de, para)
        return s
    for col, nome in colunas.items():
        nome_norm = normalizar(nome)
        if any(normalizar(p) in nome_norm for p in pistas):
            return col
    return None


def _baixar_html_acao_resultado() -> str:
    """Baixa o HTML bruto da tabela de ações do Fundamentus — mesmo padrão
    de acesso (User-Agent, decode Latin-1) usado para FIIs."""
    req = urllib.request.Request(URL_ACAO_RESULTADO, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        bruto = resp.read()
    return bruto.decode("latin-1")


def buscar_todas_acoes_fundamentus() -> dict[str, FundamentosAcao]:
    """Busca a tabela completa de ações da B3 do Fundamentus — sua base
    original e mais consolidada (ver Seção 3.2.2 do Relatório). Mesmo
    padrão de uma única chamada de rede para toda a tabela, com cache em
    memória (ver ``buscar_fundamentos_acao``)."""
    html = _baixar_html_acao_resultado()
    df = _ler_tabela_como_texto(html)  # ver docstring: evita conversões automáticas do pandas
    colunas = {c: str(c).strip().lower() for c in df.columns}

    col_papel = _achar_coluna(colunas, "papel")
    col_cotacao = _achar_coluna(colunas, "cotaç", "cotac")
    col_pl = _achar_coluna(colunas, "p/l")
    col_pvp = _achar_coluna(colunas, "p/vp")
    col_roe = _achar_coluna(colunas, "roe")
    col_roic = _achar_coluna(colunas, "roic")
    col_margem_liq = _achar_coluna(colunas, "mrg.liq", "mrg. liq", "margem liq")
    col_div_patrim = _achar_coluna(colunas, "div.brut", "dív.brut", "divida bruta")
    col_liq_corrente = _achar_coluna(colunas, "liq.corr", "liq. corr")
    col_ev_ebitda = _achar_coluna(colunas, "ev/ebitda")
    col_cresc = _achar_coluna(colunas, "cresc")

    resultado: dict[str, FundamentosAcao] = {}
    for _, linha in df.iterrows():
        ticker_bruto = linha.get(col_papel)
        if ticker_bruto is None or (isinstance(ticker_bruto, float) and pd.isna(ticker_bruto)):
            continue
        ticker = re.sub(r"\s+", "", str(ticker_bruto)).upper()
        if not ticker:
            continue

        def num(col):
            return _parse_numero_br(linha.get(col)) if col else None

        resultado[ticker] = FundamentosAcao(
            ticker=ticker,
            cotacao=num(col_cotacao) or 0.0,
            pl=num(col_pl),
            pvp=num(col_pvp),
            roe=num(col_roe),
            roic=num(col_roic),
            margem_liquida=num(col_margem_liq),
            divida_bruta_patrimonio=num(col_div_patrim),
            liquidez_corrente=num(col_liq_corrente),
            ev_ebitda=num(col_ev_ebitda),
            crescimento_receita_5a=num(col_cresc),
        )
    return resultado


_cache_tabela_acoes: dict[str, FundamentosAcao] | None = None


def buscar_fundamentos_acao(ticker: str) -> FundamentosAcao | None:
    """Busca os fundamentos de uma ação B3 específica. Mesmo padrão de
    cache em memória e fallback silencioso (devolve None) usado para FIIs
    — quem chama deve cair de volta no Yahoo Finance nesse caso. Não se
    aplica a ETFs nem a ações dos EUA (fora da cobertura do Fundamentus)."""
    global _cache_tabela_acoes
    ticker_normalizado = re.sub(r"\.SA$", "", ticker.strip().upper())
    try:
        if _cache_tabela_acoes is None:
            _cache_tabela_acoes = buscar_todas_acoes_fundamentus()
        return _cache_tabela_acoes.get(ticker_normalizado)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Proventos de FIIs (histórico de rendimentos efetivamente pagos)
# ---------------------------------------------------------------------------
# Página pública "Distribuição de Rendimentos" de cada FII: data-com, tipo,
# data de pagamento e valor por cota. Usada no teste de "preço atrativo"
# (Seção 13 do notebook) porque o histórico de rendimentos de FIIs do Yahoo
# Finance tem lacunas de vários anos. Mesmas cautelas do resto deste módulo.

URL_FII_PROVENTOS = "https://www.fundamentus.com.br/fii_proventos.php?papel={papel}&tipo=2"
_cache_proventos: dict[str, pd.Series] = {}


def _baixar_html_proventos_fii(papel: str) -> str:
    req = urllib.request.Request(URL_FII_PROVENTOS.format(papel=papel), headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("latin-1")


def proventos_fii_de_html(html: str) -> pd.Series:
    """Rendimentos por cota indexados pela data-com, a partir do HTML da
    página de proventos. Só linhas do tipo "Rendimento" (amortizações
    devolvem capital e não entram no yield); mais de um rendimento na mesma
    data-com é somado."""
    df = _ler_tabela_como_texto(html)

    def normalizar(nome) -> str:
        import unicodedata
        texto = "".join(c for c in unicodedata.normalize("NFD", str(nome)) if unicodedata.category(c) != "Mn")
        return " ".join(texto.lower().split())

    colunas = {normalizar(c): c for c in df.columns}
    c_data = next((c for n, c in colunas.items() if "data com" in n), None)
    c_tipo = next((c for n, c in colunas.items() if n.startswith("tipo")), None)
    c_valor = next((c for n, c in colunas.items() if n.startswith("valor")), None)
    if not c_data or not c_valor:
        raise ValueError(f"layout inesperado da página de proventos: {list(df.columns)}")
    if c_tipo:
        df = df[df[c_tipo].astype(str).str.lower().str.contains("rendimento")]
    datas = pd.to_datetime(df[c_data], dayfirst=True, errors="coerce")
    valores = df[c_valor].map(_parse_numero_br)
    serie = pd.Series(valores.values, index=datas.values, dtype=float)
    serie = serie[serie.index.notna() & serie.notna() & (serie > 0)]
    return serie.groupby(level=0).sum().sort_index()


def proventos_fii_detalhe_de_html(html: str) -> pd.DataFrame:
    """Proventos de um FII, um por linha, com o tipo (rendimento ou
    amortização) e a data de pagamento, para o IR. Colunas: data_com, valor
    (por cota), tipo ("rendimento" | "amortizacao"), pagamento."""
    df = _ler_tabela_como_texto(html)
    colunas = {_normalizar_coluna(c): c for c in df.columns}
    c_data = next((c for n, c in colunas.items() if "data com" in n), None)
    c_tipo = next((c for n, c in colunas.items() if n.startswith("tipo")), None)
    c_valor = next((c for n, c in colunas.items() if n.startswith("valor")), None)
    c_pag = next((c for n, c in colunas.items() if "pagamento" in n), None)
    if not c_data or not c_valor:
        raise ValueError(f"layout inesperado da página de proventos: {list(df.columns)}")
    tipo = (df[c_tipo].astype(str).map(lambda t: "amortizacao" if "amortiz" in _normalizar_coluna(t) else "rendimento")
            if c_tipo else "rendimento")
    saida = pd.DataFrame({
        "data_com": pd.to_datetime(df[c_data], dayfirst=True, errors="coerce"),
        "valor": df[c_valor].map(_parse_numero_br).astype(float),
        "tipo": tipo,
        "pagamento": (pd.to_datetime(df[c_pag].astype(str).str.strip().replace({"-": None}), dayfirst=True,
                                     errors="coerce") if c_pag else pd.NaT),
    })
    saida = saida[saida["data_com"].notna() & saida["valor"].notna() & (saida["valor"] > 0)]
    return saida.sort_values("data_com").reset_index(drop=True)


_cache_proventos_fii_detalhe: dict[str, pd.DataFrame] = {}


def buscar_proventos_fii_detalhe(ticker: str) -> pd.DataFrame | None:
    """``proventos_fii_detalhe_de_html`` da página do Fundamentus, com cache;
    None se falhar."""
    papel = ticker.upper().replace(".SA", "")
    if papel in _cache_proventos_fii_detalhe:
        return _cache_proventos_fii_detalhe[papel]
    try:
        df = proventos_fii_detalhe_de_html(_baixar_html(URL_FII_PROVENTOS.format(papel=papel), exigir="<table"))
    except Exception:
        return None
    _cache_proventos_fii_detalhe[papel] = df
    return df


def buscar_proventos_fii(ticker: str) -> pd.Series | None:
    """Histórico de rendimentos pagos por cota de um FII (Fundamentus), com
    cache em memória. Devolve None se a busca falhar."""
    papel = ticker.upper().replace(".SA", "")
    if papel in _cache_proventos:
        return _cache_proventos[papel]
    try:
        serie = proventos_fii_de_html(_baixar_html_proventos_fii(papel))
    except Exception:
        return None
    _cache_proventos[papel] = serie
    return serie


# ---------------------------------------------------------------------------
# Proventos de ações (dividendos e JCP): conferência de lacunas do Yahoo
# ---------------------------------------------------------------------------
# Usados só para CONFERIR anos em que o Yahoo não registra proventos (casos
# CPFE3 2024-2025 e KLBN11 2026): o valor por ação do Fundamentus pode estar
# em outra escala depois de desdobramentos e bonificações, então não entra no
# cálculo do dividend yield.

URL_ACAO_PROVENTOS = "https://www.fundamentus.com.br/proventos.php?papel={papel}&tipo=2"
_cache_proventos_acao: dict[str, pd.Series] = {}


def _normalizar_coluna(nome) -> str:
    import unicodedata
    texto = "".join(c for c in unicodedata.normalize("NFD", str(nome)) if unicodedata.category(c) != "Mn")
    return " ".join(texto.lower().split())


def proventos_acao_de_html(html: str) -> pd.Series:
    """Proventos por ação (dividendos, JCP, rendimentos) indexados pela data
    ("data com") da página de proventos de uma ação; o valor é dividido pela
    coluna "por quantas ações" quando ela existe. Procura, entre TODAS as
    tabelas da página, a que tem as colunas de data e de valor (o cabeçalho
    traz setas de ordenação, ex.: "Data ▼▲")."""
    # thousands=None: "2,7540" e "1.234,56" chegam como texto e são convertidos por _parse_numero_br
    try:
        tabelas = pd.read_html(io.StringIO(html), thousands=None, flavor="lxml")
    except ValueError:  # "No tables found": papel sem página de proventos de ação (ex.: um FII)
        raise ValueError("a página não tem tabela de proventos (o ativo é mesmo uma ação?)")
    n_tabelas = len(tabelas)
    for df in tabelas:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" ".join(str(p) for p in c if "Unnamed" not in str(p)) for c in df.columns]
        colunas = {_normalizar_coluna(c): c for c in df.columns}
        c_data = next((c for n, c in colunas.items() if n.startswith("data") and "pagamento" not in n), None)
        c_valor = next((c for n, c in colunas.items() if n.startswith("valor")), None)
        if not c_data or not c_valor:
            continue
        c_qtd = next((c for n, c in colunas.items() if "quantas" in n), None)
        datas = pd.to_datetime(df[c_data], dayfirst=True, errors="coerce")
        valores = df[c_valor].astype(str).map(_parse_numero_br).astype(float)
        if c_qtd:
            qtd = df[c_qtd].astype(str).map(_parse_numero_br).astype(float)
            valores = valores / qtd.where(qtd > 0, 1).fillna(1)
        serie = pd.Series(valores.values, index=datas.values, dtype=float)
        serie = serie[serie.index.notna() & serie.notna() & (serie > 0)]
        return serie.groupby(level=0).sum().sort_index()
    raise ValueError(f"nenhuma tabela com colunas de data e valor ({n_tabelas} tabela(s) na página)")


ERRO_PROVENTOS_ACAO: dict[str, str] = {}  # último motivo de falha por papel, mostrado no card


def _tipo_provento(texto) -> str:
    t = _normalizar_coluna(texto)
    if "jrs" in t or "juros" in t:
        return "jcp"
    if "divid" in t or "rend" in t:
        return "dividendo"
    return "outro"


def proventos_acao_detalhe_de_html(html: str) -> pd.DataFrame:
    """Proventos de uma ação, um por linha, com o TIPO (dividendo ou JCP) e a
    DATA DE PAGAMENTO, que contam para o IR (o JCP tem 15% retido na fonte; a
    declaração segue o ano do pagamento). Colunas: data_com, valor (por ação,
    na escala da época), tipo, pagamento (NaT se ainda sem data)."""
    try:
        tabelas = pd.read_html(io.StringIO(html), thousands=None, flavor="lxml")
    except ValueError:
        raise ValueError("a página não tem tabela de proventos (o ativo é mesmo uma ação?)")
    for df in tabelas:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" ".join(str(p) for p in c if "Unnamed" not in str(p)) for c in df.columns]
        colunas = {_normalizar_coluna(c): c for c in df.columns}
        c_data = next((c for n, c in colunas.items() if n.startswith("data") and "pagamento" not in n), None)
        c_valor = next((c for n, c in colunas.items() if n.startswith("valor")), None)
        if not c_data or not c_valor:
            continue
        c_tipo = next((c for n, c in colunas.items() if n.startswith("tipo")), None)
        c_pag = next((c for n, c in colunas.items() if "pagamento" in n), None)
        c_qtd = next((c for n, c in colunas.items() if "quantas" in n), None)
        valores = df[c_valor].astype(str).map(_parse_numero_br).astype(float)
        if c_qtd:
            qtd = df[c_qtd].astype(str).map(_parse_numero_br).astype(float)
            valores = valores / qtd.where(qtd > 0, 1).fillna(1)
        saida = pd.DataFrame({
            "data_com": pd.to_datetime(df[c_data], dayfirst=True, errors="coerce"),
            "valor": valores,
            "tipo": df[c_tipo].map(_tipo_provento) if c_tipo else "dividendo",
            "pagamento": (pd.to_datetime(df[c_pag].astype(str).str.strip().replace({"-": None}),
                                         dayfirst=True, errors="coerce") if c_pag else pd.NaT),
        })
        saida = saida[saida["data_com"].notna() & saida["valor"].notna() & (saida["valor"] > 0)]
        return saida.sort_values("data_com").reset_index(drop=True)
    raise ValueError("nenhuma tabela com colunas de data e valor")


_cache_proventos_detalhe: dict[str, pd.DataFrame] = {}


def buscar_proventos_acao_detalhe(ticker: str) -> pd.DataFrame | None:
    """``proventos_acao_detalhe_de_html`` da página do Fundamentus, com cache;
    None se falhar."""
    papel = ticker.upper().replace(".SA", "")
    if papel in _cache_proventos_detalhe:
        return _cache_proventos_detalhe[papel]
    try:
        df = proventos_acao_detalhe_de_html(_baixar_html(URL_ACAO_PROVENTOS.format(papel=papel), exigir="<table"))
    except Exception:
        return None
    _cache_proventos_detalhe[papel] = df
    return df


def buscar_proventos_acao(ticker: str) -> pd.Series | None:
    """Proventos de uma ação (Fundamentus), com cache; None se falhar (o
    motivo fica em ``ERRO_PROVENTOS_ACAO``)."""
    papel = ticker.upper().replace(".SA", "")
    if papel in _cache_proventos_acao:
        return _cache_proventos_acao[papel]
    try:
        req = urllib.request.Request(URL_ACAO_PROVENTOS.format(papel=papel), headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            serie = proventos_acao_de_html(resp.read().decode("latin-1"))
    except Exception as e:
        ERRO_PROVENTOS_ACAO[papel] = f"{type(e).__name__}: {str(e)[:120]}"
        return None
    ERRO_PROVENTOS_ACAO.pop(papel, None)
    _cache_proventos_acao[papel] = serie
    return serie


# =============================================================================
# FII: participação dos imóveis no patrimônio (página de detalhes)
# =============================================================================

URL_FII_DETALHES = "https://www.fundamentus.com.br/detalhes.php?papel={papel}"
_cache_imoveis_pl: dict[str, float | None] = {}


def imoveis_pl_de_html(html: str) -> float | None:
    """'Imóveis/PL do FII' da página de detalhes (ex.: '3,2%' -> 0.032).
    Distingue um fundo de recebíveis que tem um imóvel recebido em pagamento
    de dívida (RECR11: 1 imóvel, 3,2% do patrimônio) de um fundo de tijolo —
    o segmento "Multicategoria" não diz qual é qual."""
    texto = re.sub(r"<[^>]+>", "\n", html)
    texto = re.sub(r"&nbsp;|\xa0", " ", texto)
    partes = [p.strip() for p in texto.split("\n") if p.strip()]
    for i, parte in enumerate(partes):
        if re.sub(r"\s+", " ", parte).lower().startswith("imóveis/pl"):
            for seguinte in partes[i + 1:i + 4]:
                m = re.fullmatch(r"(-?[\d.]+,?\d*)\s*%", seguinte)
                if m:
                    valor = _parse_numero_br(m.group(1))
                    return valor / 100 if valor is not None else None
            return None
    return None


def buscar_imoveis_pl_fii(ticker: str) -> float | None:
    """Imóveis/PL de um FII (Fundamentus), com cache em memória; None se a
    página não puder ser lida."""
    papel = ticker.upper().replace(".SA", "")
    if papel in _cache_imoveis_pl:
        return _cache_imoveis_pl[papel]
    try:
        req = urllib.request.Request(URL_FII_DETALHES.format(papel=papel), headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            valor = imoveis_pl_de_html(resp.read().decode("latin-1"))
    except Exception:
        return None
    _cache_imoveis_pl[papel] = valor
    return valor


# =============================================================================
# P/L de referência: segmento (ou setor) e bolsa — 17/11/2026
# =============================================================================
# A página de detalhes de cada ação traz links para a lista das empresas do
# mesmo setor e do mesmo segmento (resultado.php?setor=N / ?segmento=N), no
# mesmo formato da tabela geral. A referência é a MEDIANA do P/L das empresas
# com lucro (P/L entre 0 e 100) e negociadas (liquidez média de 2 meses de pelo
# menos R$ 1 milhão por dia). O segmento só vale com pelo menos 5 empresas.
URL_ACAO_DETALHES = "https://www.fundamentus.com.br/detalhes.php?papel={papel}"
URL_RESULTADO_GRUPO = "https://www.fundamentus.com.br/resultado.php?{tipo}={id}"
PL_MAXIMO_REFERENCIA = 100.0
LIQUIDEZ_MINIMA_REFERENCIA = 1_000_000.0
MINIMO_EMPRESAS_SEGMENTO = 5
MINIMO_EMPRESAS_SETOR = 3  # com 1 ou 2 empresas a "mediana" é o P/L de uma delas (LEVE3: 40,1)
_cache_html: dict[str, str] = {}
_ultimo_pedido = 0.0
_trava_pedidos = threading.Lock()  # a pausa entre pedidos vale também com buscas em paralelo


def _baixar_html(url: str, tentativas: int = 4, pausa: float = 1.0, exigir: str | None = None) -> str:
    """Baixa com pausa entre pedidos e novas tentativas: o Fundamentus recusa
    pedidos seguidos (no teste de 17/11/2026, só a primeira ação recebeu o P/L
    do segmento; as demais ficaram sem). Guarda só o que deu certo.

    O Fundamentus às vezes responde "200 OK" com a página VAZIA quando recebe
    pedidos seguidos (no painel, 17/11/2026: "XMLSyntaxError: no text parsed
    from document" em Seguradoras, Energia Elétrica, Petróleo...). Página sem
    o trecho ``exigir`` (ex.: "<table") conta como falha: nova tentativa, com
    pausa maior, e nada vai para o cache."""
    import time
    if url in _cache_html:
        return _cache_html[url]
    global _ultimo_pedido
    erro = None
    for n in range(tentativas):
        with _trava_pedidos:
            espera = pausa * (2 ** n) - (time.monotonic() - _ultimo_pedido)  # só o que falta da pausa
            if espera > 0:
                time.sleep(espera)
            _ultimo_pedido = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=20) as resp:
                texto = resp.read().decode("latin-1")
            if not texto.strip() or (exigir and exigir not in texto.lower()):
                raise ValueError("página vazia ou incompleta do Fundamentus")
            _cache_html[url] = texto
            return texto
        except Exception as e:
            erro = e
    raise erro


def grupos_setoriais_de_html(html: str) -> list[dict]:
    """Links de setor e segmento da página de detalhes, do mais específico
    (segmento) para o mais amplo (setor): [{"tipo", "id", "nome"}]."""
    import html as _html
    achados = {}
    for tipo, ident, nome in re.findall(r'resultado\.php\?(setor|segmento)=(\d+)[^>]*>\s*([^<]+?)\s*<', html):
        achados.setdefault(tipo, {"tipo": tipo, "id": ident, "nome": _html.unescape(nome).strip()})
    return [achados[t] for t in ("segmento", "setor") if t in achados]


def tabela_pl_de_html(html: str) -> pd.DataFrame:
    """Papel, P/L e liquidez média de 2 meses de uma tabela de resultado."""
    df = _ler_tabela_como_texto(html)
    colunas = {c: str(c).strip().lower() for c in df.columns}
    col_papel = _achar_coluna(colunas, "papel")
    col_pl = _achar_coluna(colunas, "p/l")
    col_liq = _achar_coluna(colunas, "liq.2m", "liq. 2m", "liq.2 m")
    linhas = []
    for _, linha in df.iterrows():
        papel = re.sub(r"\s+", "", str(linha.get(col_papel, ""))).upper()
        if not papel or papel == "NAN":
            continue
        linhas.append({"papel": papel, "pl": _parse_numero_br(linha.get(col_pl)),
                       "liquidez": _parse_numero_br(linha.get(col_liq)) if col_liq else None})
    return pd.DataFrame(linhas, columns=["papel", "pl", "liquidez"])


def mediana_pl(tabela: pd.DataFrame | None, excluir: str | None = None) -> tuple[float | None, int]:
    """(mediana do P/L das empresas com lucro e negociadas, número delas)."""
    if tabela is None or tabela.empty:
        return None, 0
    t = tabela[(tabela["pl"] > 0) & (tabela["pl"] <= PL_MAXIMO_REFERENCIA)]
    if "liquidez" in t and t["liquidez"].notna().any():
        t = t[t["liquidez"].fillna(0) >= LIQUIDEZ_MINIMA_REFERENCIA]
    if excluir:
        t = t[t["papel"] != excluir]
    if t.empty:
        return None, 0
    return float(t["pl"].median()), int(len(t))


def referencias_pl(papel: str, grupos: list[tuple[dict, pd.DataFrame]], bolsa: pd.DataFrame | None) -> dict:
    """{"grupo": {"tipo", "nome", "mediana", "n"} | None, "bolsa": {"mediana", "n"} | None}.
    Usa o segmento se tiver ao menos ``MINIMO_EMPRESAS_SEGMENTO`` empresas
    além da própria; senão, o setor."""
    escolhido = None
    motivos = []
    for info, tabela in grupos:
        if tabela is None:
            motivos.append(f"{info['tipo']} {info['nome']}: {info.get('erro', 'não baixado')}")
            continue
        mediana, n = mediana_pl(tabela, excluir=papel)
        minimo = MINIMO_EMPRESAS_SEGMENTO if info["tipo"] == "segmento" else MINIMO_EMPRESAS_SETOR
        if mediana is None or n < minimo:
            motivos.append(f"{info['tipo']} {info['nome']}: {n} empresa(s) com lucro e liquidez")
            continue
        escolhido = {"tipo": info["tipo"], "nome": info["nome"], "id": info.get("id"), "mediana": mediana, "n": n}
        break
    mediana_b, n_b = mediana_pl(bolsa)
    return {"grupo": escolhido, "bolsa": {"mediana": mediana_b, "n": n_b} if mediana_b else None,
            "nomes": {info["tipo"]: info["nome"] for info, _ in grupos},
            "motivo_sem_grupo": None if escolhido else ("; ".join(motivos) or "links de setor não encontrados"),
            # falha de download (tenta de novo na próxima carga) x poucas empresas comparáveis
            "sem_grupo_por_falha": (not escolhido) and (not grupos or any(t is None for _, t in grupos))}


def buscar_referencias_pl(ticker: str) -> dict | None:
    """Referências de P/L de uma ação da B3 (segmento ou setor, e bolsa). None se falhar."""
    papel = re.sub(r"\.SA$", "", ticker.strip().upper())
    try:
        grupos = []
        for info in grupos_setoriais_de_html(_baixar_html(URL_ACAO_DETALHES.format(papel=papel),
                                                          exigir="<table")):
            try:
                grupos.append((info, tabela_pl_de_html(_baixar_html(URL_RESULTADO_GRUPO.format(**info), exigir="<table"))))
            except Exception as e:
                grupos.append(({**info, "erro": f"{type(e).__name__}: {str(e)[:60]}"}, None))
        try:
            bolsa = tabela_pl_de_html(_baixar_html(URL_ACAO_RESULTADO, exigir="<table"))
        except Exception:
            bolsa = None
        ref = referencias_pl(papel, grupos, bolsa)
        ref["completa"] = bool(ref["grupo"] and ref["bolsa"])
        return ref if (ref["grupo"] or ref["bolsa"]) else None
    except Exception:
        return None


def tabela_pares_de_html(html: str) -> pd.DataFrame:
    """Tabela de um segmento/setor (resultado.php?segmento=N) com as colunas
    da comparação com os pares: papel, cotação, P/L, P/VP, DY, ROE, liquidez."""
    df = _ler_tabela_como_texto(html)
    colunas = {c: str(c).strip().lower() for c in df.columns}
    cols = {"papel": _achar_coluna(colunas, "papel"), "cotacao": _achar_coluna(colunas, "cotaç", "cotac"),
            "pl": _achar_coluna(colunas, "p/l"), "pvp": _achar_coluna(colunas, "p/vp"),
            "dy": _achar_coluna(colunas, "div.yield", "div. yield", "dividend"), "roe": _achar_coluna(colunas, "roe"),
            "liquidez": _achar_coluna(colunas, "liq.2m", "liq. 2m", "liq.2 m")}
    linhas = []
    for _, linha in df.iterrows():
        papel = re.sub(r"\s+", "", str(linha.get(cols["papel"], ""))).upper()
        if not papel or papel == "NAN":
            continue
        linhas.append({k: (papel if k == "papel" else (_parse_numero_br(linha.get(c)) if c else None))
                       for k, c in cols.items()})
    return pd.DataFrame(linhas, columns=list(cols))


def buscar_grupos_setoriais(ticker: str) -> list[dict]:
    """Segmento e setor de uma ação no Fundamentus ([] se falhar). Independe
    da mediana do P/L: a comparação com os pares usa o segmento mesmo quando
    ele tem poucas empresas com lucro para servir de referência de P/L."""
    papel = re.sub(r"\.SA$", "", ticker.strip().upper())
    try:
        return grupos_setoriais_de_html(_baixar_html(URL_ACAO_DETALHES.format(papel=papel), exigir="<table"))
    except Exception:
        return []


def buscar_tabela_pares(tipo: str, ident: str) -> pd.DataFrame | None:
    """Empresas do mesmo segmento/setor no Fundamentus (a página já é baixada
    para a mediana do P/L, então costuma vir do cache). None se falhar."""
    try:
        return tabela_pares_de_html(_baixar_html(URL_RESULTADO_GRUPO.format(tipo=tipo, id=ident), exigir="<table"))
    except Exception:
        return None
