"""Contexto de cada ativo para os cards do painel.

Três peças, todas sem I/O (recebem séries e dicionários já baixados):

- ``regua_faixas``: onde o preço de hoje está em relação às faixas da regra
  (aumentar / fora das faixas / realizar), com os preços em que cada faixa
  começa e o próximo degrau;
- ``faixa_12m``: mínima e máxima dos últimos 12 meses e a posição do preço;
- ``indicadores_contexto``: os poucos indicadores que o card mostra, por tipo
  de ativo, com a mesma leitura dos limiares do motor de pontuação;
- ``preco_atrativo_hoje`` (FIIs): o critério de "preço atrativo" do teste da
  Seção 13 do notebook (yield 15% acima da média de 24 meses do próprio FII,
  com rendimentos estáveis), aplicado ao mês de hoje.

O contexto descreve o ativo; não muda os cenários nem a regra de faixas.
"""
from __future__ import annotations

import math

import pandas as pd

from .fundamentalistas import classificar_fii, tem_imoveis

from .oportunidades import (
    DESCONTO_MINIMO_YIELD,
    PVP_ABAIXO_DA_MEDIA,
    PVP_DESCONTO,
    avaliar_fii_mes_a_mes,
)
from .raio_x import paga_x_gera, rendimento_real_anual, sinal_cap_rate, sinal_rendimento_real
from .regra_posicao import CONFIG_REGRA_PADRAO

# Escala da régua: trecho de queda | fora das faixas | realização, nas
# proporções 1:2:1. Os extremos da escala só posicionam o marcador.
_PISO_ESCALA = -0.40
_TETO_ESCALA = 1.00
_PROPORCOES = (0.25, 0.50, 0.25)


def _cfg(config):
    return CONFIG_REGRA_PADRAO if config is None else {**CONFIG_REGRA_PADRAO, **config}


def _sem_fuso(serie):
    if serie is None:
        return pd.Series(dtype=float)
    if getattr(serie.index, "tz", None) is not None:
        serie = serie.copy()
        serie.index = serie.index.tz_localize(None)
    return serie.sort_index()


def _interpolar(v, a, b):
    return 0.0 if b == a else min(max((v - a) / (b - a), 0.0), 1.0)


def regua_faixas(preco_medio: float, preco: float, config: dict | None = None) -> dict | None:
    """Situação do preço nas faixas da regra, para desenhar a régua.

    Devolve ``situacao`` ('queda' | 'fora' | 'realizacao'), ``variacao``,
    os preços de início das faixas (``preco_queda`` e ``preco_realizacao``),
    ``posicao`` do marcador (0 a 1, na escala 1:2:1), o ``degrau`` atingido
    (ex.: 0,60 = faixa de +60%) e o ``proximo`` degrau na mesma direção
    (``{"faixa", "preco", "venda_total"}``), quando houver."""
    if not preco_medio or preco_medio <= 0 or preco is None or preco <= 0:
        return None
    cfg = _cfg(config)
    vendas = sorted(f[0] for f in cfg["faixas_venda"])
    compras = sorted((f[0] for f in cfg["faixas_compra"]), reverse=True)  # -0,15, -0,25
    inicio_real, inicio_queda = vendas[0], compras[0]
    var = preco / preco_medio - 1
    q, f, r = _PROPORCOES
    if var <= inicio_queda + 1e-9:
        situacao = "queda"
        posicao = q * _interpolar(var, _PISO_ESCALA, inicio_queda)
        atingidos = [c for c in compras if var <= c + 1e-9]
        degrau = atingidos[-1]
        mais_fundos = [c for c in compras if c < degrau - 1e-9]
        proximo = ({"faixa": mais_fundos[0], "preco": preco_medio * (1 + mais_fundos[0]), "venda_total": False}
                   if mais_fundos else None)
    elif var >= inicio_real - 1e-9:
        situacao = "realizacao"
        posicao = q + f + r * _interpolar(var, inicio_real, _TETO_ESCALA)
        degrau = max(v for v in vendas if var >= v - 1e-9)
        acima = [v for v in vendas if v > degrau + 1e-9]
        fracao_de = {fx: fr for fx, fr in cfg["faixas_venda"]}
        proximo = ({"faixa": acima[0], "preco": preco_medio * (1 + acima[0]),
                    "venda_total": fracao_de.get(acima[0], 0) >= 1.0} if acima else None)
    else:
        situacao = "fora"
        posicao = q + f * _interpolar(var, inicio_queda, inicio_real)
        degrau, proximo = None, None
    return {
        "situacao": situacao, "variacao": var, "preco": preco, "preco_medio": preco_medio,
        "preco_queda": preco_medio * (1 + inicio_queda), "preco_realizacao": preco_medio * (1 + inicio_real),
        "posicao": min(max(posicao, 0.02), 0.98), "degrau": degrau, "proximo": proximo,
    }


def cdi_liquido_12m(cdi_diario: pd.Series | None, ir: float = 0.175) -> float | None:
    """CDI acumulado dos últimos 12 meses, líquido de IR (17,5%, aplicação de
    6 meses a 2 anos), a partir da série diária do Banco Central (% ao dia)."""
    if cdi_diario is None or len(cdi_diario) == 0:
        return None
    s = cdi_diario.dropna()
    s = s[s.index > s.index[-1] - pd.Timedelta(days=365)]
    if s.empty:
        return None
    bruto = float((1 + s / 100).prod() - 1)
    return bruto * (1 - ir)


def faixa_12m(precos: pd.Series) -> dict | None:
    """Mínima e máxima dos últimos 12 meses (com as datas), a média dos
    fechamentos, o preço de hoje e a posição dele entre as duas (0 = na
    mínima, 1 = na máxima)."""
    p = _sem_fuso(precos).dropna()
    if p.empty:
        return None
    janela = p[p.index > p.index[-1] - pd.Timedelta(days=365)]
    minima, maxima, preco = float(janela.min()), float(janela.max()), float(p.iloc[-1])
    if minima <= 0 or maxima <= 0:
        return None
    media = float(janela.mean())
    return {
        "minima": minima, "maxima": maxima, "preco": preco,
        "data_minima": janela.idxmin(), "data_maxima": janela.idxmax(),
        "media": media, "preco_x_media": preco / media - 1 if media > 0 else None,
        "abaixo_da_maxima": max(0.0, 1 - preco / maxima),
        "acima_da_minima": max(0.0, preco / minima - 1),
        "posicao": _interpolar(preco, minima, maxima) if maxima > minima else 0.5,
    }


def motivo_sem_historico(precos: pd.Series | None, dividendos: pd.Series | None, hoje=None) -> str:
    """Por que o "O preço está atrativo?" não pôde ser calculado (caso
    AFHI11): o teste precisa de 3 anos (12 meses para o yield + 24 para a
    média), com ao menos 10 pagamentos em cada janela de 12 meses."""
    p, d = _sem_fuso(precos), _sem_fuso(dividendos)
    p = p.dropna() if p is not None else pd.Series(dtype=float)
    d = d.dropna() if d is not None else pd.Series(dtype=float)
    if p.empty:
        return "Sem cotações para calcular o yield."
    if d.empty:
        return "Sem rendimentos registrados nas fontes."
    hoje = pd.Timestamp(hoje) if hoje is not None else p.index[-1]
    inicio = max(p.index[0], d.index[0])
    meses = (hoje.year - inicio.year) * 12 + hoje.month - inicio.month
    if meses < 36:
        return (f"O histórico disponível começa em {inicio:%m/%Y} (cotações desde {p.index[0]:%m/%Y}, rendimentos "
                f"desde {d.index[0]:%m/%Y}): são precisos 3 anos — 12 meses para o yield e 24 para a média do "
                "próprio fundo.")
    fim = hoje.to_period("M") - 1
    janela = pd.period_range(fim - 35, fim, freq="M")
    pagos = set(d.index.to_period("M"))
    faltando = [m for m in janela if m not in pagos]
    if faltando:
        lista = ", ".join(f"{m.month:02d}/{m.year}" for m in faltando[:6]) + ("…" if len(faltando) > 6 else "")
        return (f"Faltam rendimentos em {len(faltando)} dos últimos 36 meses ({lista}) — pode ser lacuna da fonte. "
                "O teste exige ao menos 10 pagamentos em cada janela de 12 meses, para não confundir lacuna com "
                "corte de renda.")
    return "O histórico de rendimentos não permitiu calcular a média dos últimos 24 meses."


def preco_atrativo_hoje(precos: pd.Series, dividendos: pd.Series,
                        valor_patrimonial: pd.Series | None = None, pvp_atual: float | None = None) -> dict | None:
    """Critérios de preço atrativo de FIIs do teste da Seção 13 no mês de hoje.

    ``nivel`` resume a resposta do card:
    - "forte": caminho 2 (yield 15% acima da própria média, rendimentos
      estáveis) E P/VP abaixo de 0,95 — caminho 4c, o sinal mais forte do teste;
    - "sim": só o caminho 2;
    - "desconto": rendimentos estáveis e P/VP abaixo de 0,95 ou 10% abaixo da
      própria média de 24 meses (4a/4b), sem o caminho 2 — evidência só com
      juros altos;
    - "nao": nenhum critério.
    O P/VP vem do valor patrimonial da CVM (``valor_patrimonial``, na escala
    dos preços); sem ele, usa ``pvp_atual`` (Fundamentus), sem a média de 24
    meses. ``None`` quando o histórico de rendimentos não permite calcular
    (menos de 3 anos completos ou lacunas recentes)."""
    df = avaliar_fii_mes_a_mes(precos, dividendos, None, valor_patrimonial=valor_patrimonial)
    if df.empty:
        return None
    ultima = df.iloc[-1]
    y, media = ultima.get("yield"), ultima.get("yield_medio_24m")
    if y is None or media is None or pd.isna(y) or pd.isna(media) or media <= 0:
        return None
    limiar = (1 + DESCONTO_MINIMO_YIELD) * media
    estavel = bool(ultima.get("estavel")) if pd.notna(ultima.get("estavel")) else None
    pvp = ultima.get("pvp")
    pvp = float(pvp) if pvp is not None and pd.notna(pvp) else (float(pvp_atual) if pvp_atual else None)
    pvp_medio = ultima.get("pvp_medio_24m")
    pvp_medio = float(pvp_medio) if pvp_medio is not None and pd.notna(pvp_medio) else None
    yield_alto = bool(y >= limiar)
    desconto_abs = pvp is not None and pvp < PVP_DESCONTO
    desconto_hist = pvp is not None and pvp_medio is not None and pvp <= (1 - PVP_ABAIXO_DA_MEDIA) * pvp_medio
    caminho2 = yield_alto and bool(estavel)
    if caminho2 and desconto_abs:
        nivel = "forte"
    elif caminho2:
        nivel = "sim"
    elif estavel and (desconto_abs or desconto_hist):
        nivel = "desconto"
    else:
        nivel = "nao"
    return {
        "yield": float(y), "yield_medio_24m": float(media), "limiar": float(limiar),
        "estavel": estavel, "atende": caminho2, "yield_alto": yield_alto,
        "pvp": pvp, "pvp_medio_24m": pvp_medio, "desconto": bool(desconto_abs or desconto_hist),
        "nivel": nivel,
    }


# ---------------------------------------------------------------------------
# Indicadores do card (mesmos limiares do motor de pontuação)
# ---------------------------------------------------------------------------

BOM, NEUTRO, ATENCAO = "bom", "neutro", "atencao"


def _ind(nome, valor, leitura, nivel):
    return {"nome": nome, "valor": valor, "leitura": leitura, "nivel": nivel}


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _pct(v, casas=1):
    return f"{v * 100:.{casas}f}%".replace(".", ",")


def _dec(v, casas=2):
    return f"{v:.{casas}f}".replace(".", ",")


def _tendencia(tec):
    sma200 = getattr(tec, "sma200", None)
    preco = getattr(tec, "preco_atual", None)
    if sma200 is None or preco is None:
        return _ind("Tendência (MM200)", "—", "sem histórico", NEUTRO)
    if preco > sma200:
        return _ind("Tendência (MM200)", "acima da média", "alta", BOM)
    return _ind("Tendência (MM200)", "abaixo da média", "baixa", ATENCAO)


def _rsi(tec):
    rsi = _num(getattr(tec, "rsi14", None))
    if rsi is None:
        return _ind("RSI 14", "—", "sem histórico", NEUTRO)
    if rsi < 30:  # convenção de mercado: abaixo de 30, sobrevendido
        return _ind("RSI 14", _dec(rsi, 0), "sobrevendido", BOM)
    if rsi < 40:
        return _ind("RSI 14", _dec(rsi, 0), "perto de sobrevendido", BOM)
    if rsi > 70:
        return _ind("RSI 14", _dec(rsi, 0), "sobrecomprado", ATENCAO)
    return _ind("RSI 14", _dec(rsi, 0), "neutro", NEUTRO)


def _dy(div, limite, nome="Dividend yield 12m"):
    dy = _num(getattr(div, "dy_12m_real", None)) if div else None
    if dy is None:
        return _ind(nome, "—", "sem pagamentos", NEUTRO)
    return _ind(nome, _pct(dy), "acima de " + _pct(limite, 0) if dy > limite else "abaixo de " + _pct(limite, 0),
                BOM if dy > limite else NEUTRO)


def _renda_vs_cdi(valor, cdi_liquido, nome, extra=""):
    """Dividend yield (ou yield de FII) comparado ao CDI líquido de IR:
    dividendos de ações e rendimentos de FIIs são isentos, então a régua
    justa é o que o mesmo dinheiro renderia no CDI depois do imposto. Bom:
    igual ou acima do CDI líquido; neutro: de 70% a 100% dele; atenção:
    abaixo de 70%. A régua acompanha os juros: com a Selic alta, um yield
    de 6% não aparece mais como positivo."""
    ref = f"CDI líquido ({_pct(cdi_liquido)})"
    if valor >= cdi_liquido:
        return _ind(nome, _pct(valor), extra + "acima do " + ref, BOM)
    if valor >= 0.7 * cdi_liquido:
        return _ind(nome, _pct(valor), extra + "abaixo do " + ref, NEUTRO)
    return _ind(nome, _pct(valor), extra + "bem abaixo do " + ref, ATENCAO)


def _pl(fund, bom_abaixo, atencao_acima):
    pl = _num((fund or {}).get("pl"))
    if pl is None or pl <= 0:
        return _ind("P/L", "—", "não aplicável" if pl is not None else "sem dado", NEUTRO)
    if pl < bom_abaixo:
        return _ind("P/L", _dec(pl, 1), "baixo", BOM)
    if pl > atencao_acima:
        return _ind("P/L", _dec(pl, 1), "alto", ATENCAO)
    return _ind("P/L", _dec(pl, 1), "intermediário", NEUTRO)


def eh_fii_de_tijolo(fund: dict | None) -> bool:
    """Mesmo critério do motor (pontuar_fii): tijolo ou híbrido, pelo segmento
    (``classificar_fii``)."""
    return tem_imoveis(fund)


def _vacancia(fund: dict) -> list[dict]:
    """Vacância, só para FIIs de tijolo e híbridos (``classificar_fii``)."""
    if not eh_fii_de_tijolo(fund):
        return []
    vac = _num(fund.get("vacancia_media"))
    nome = "Vacância (híbrido)" if classificar_fii(fund) == "hibrido" else "Vacância"
    if vac is None:
        return [_ind(nome, "—", "sem dado", NEUTRO)]
    if vac < 0.05:
        return [_ind(nome, _pct(vac), "baixa", BOM)]
    if vac > 0.15:
        return [_ind(nome, _pct(vac), "alta", ATENCAO)]
    return [_ind(nome, _pct(vac), "moderada", NEUTRO)]


def _nivel(sinal):
    return {"bom": BOM, "ruim": ATENCAO}.get(sinal, NEUTRO)


def indicadores_fii_extras(fund: dict | None, dy: float | None, dividendos: pd.Series | None = None,
                           ipca_mensal: pd.Series | None = None, juro_real: float | None = None,
                           hoje=None) -> list[dict]:
    """Os três sinais de qualidade da renda de um FII, iguais aos do Raio-X:
    paga × gera (rendimento pago contra o FFO), rendimento acima da inflação
    (3 anos, por cota) e, só para tijolo, renda dos imóveis ÷ preço (cap
    rate) contra o juro real do Tesouro IPCA+. Item sem dado não aparece."""
    fund = fund or {}
    itens = []
    ffo = _num(fund.get("ffo_yield"))
    if dy and ffo and dy > 0 and ffo > 0:
        s = paga_x_gera(dy, ffo)
        leitura = {"ruim": "paga mais do que gera", "bom": "paga o que gera"}.get(s, "paga um pouco acima do que gera")
        itens.append(_ind("Paga × gera", f"{_pct(dy)} · {_pct(ffo)}", leitura, _nivel(s)))
    r = None
    if dividendos is not None and ipca_mensal is not None:
        try:
            r = rendimento_real_anual(dividendos, ipca_mensal, hoje)
        except Exception:
            r = None
    if r is not None:
        s = sinal_rendimento_real(r)
        leitura = {"bom": "ganhou da inflação em 3 anos", "ruim": "perdeu da inflação em 3 anos"}.get(
            s, "empatou com a inflação em 3 anos")
        itens.append(_ind("Rendimento acima da inflação", _pct(r).replace("-", "−") + " ao ano", leitura, _nivel(s)))
    cap = _num(fund.get("cap_rate"))
    if eh_fii_de_tijolo(fund) and cap and juro_real is not None:
        itens.append(_ind("Renda dos imóveis ÷ preço", _pct(cap),
                          f"Tesouro IPCA+ paga {_pct(juro_real)} + inflação", _nivel(sinal_cap_rate(cap, juro_real))))
    return itens


def indicadores_contexto(tipo: str | None, tec, fund: dict | None, div,
                         preco_atrativo: dict | None = None, cdi_liquido_aa: float | None = None) -> list[dict]:
    """Os indicadores do bloco "Contexto do ativo", por tipo.

    FIIs: yield 12 meses (contra a própria média, quando houver), P/VP,
    rendimentos estáveis e vacância (só FII de tijolo) — sem tendência nem
    RSI, que num FII refletem mais o ciclo de juros e o curtíssimo prazo.
    Ações e ETFs: tendência (MM200), RSI, P/L (ações) e dividend yield.

    Com ``cdi_liquido_aa`` (CDI dos últimos 12 meses, líquido de IR), o
    yield de FIIs, ações B3 e ETFs B3 é comparado a ele (``_renda_vs_cdi``);
    sem ele, valem os limites fixos do motor de pontuação."""
    fund = fund or {}
    if tipo == "fii":
        itens = []
        dy = _num(getattr(div, "dy_12m_real", None)) if div else None
        if preco_atrativo and cdi_liquido_aa:
            # yield x própria média, P/VP e estabilidade ficam nas caixinhas do
            # "O preço está atrativo?": aqui só a comparação com o CDI e a vacância
            itens.append(_renda_vs_cdi(preco_atrativo["yield"], cdi_liquido_aa, "Yield 12 meses"))
            itens += _vacancia(fund)
            return itens
        elif preco_atrativo:
            y, m = preco_atrativo["yield"], preco_atrativo["yield_medio_24m"]
            itens.append(_ind("Yield 12 meses", _pct(y), f"média de 2 anos: {_pct(m)}", BOM if y >= m else NEUTRO))
        elif dy is not None and cdi_liquido_aa:
            itens.append(_renda_vs_cdi(dy, cdi_liquido_aa, "Yield 12 meses"))
        elif dy is not None:
            itens.append(_ind("Yield 12 meses", _pct(dy), "sem média de 2 anos", NEUTRO))
        else:
            itens.append(_ind("Yield 12 meses", "—", "sem pagamentos", NEUTRO))
        pvp = _num(fund.get("pvp"))
        if pvp is None:
            itens.append(_ind("P/VP", "—", "sem dado", NEUTRO))
        elif pvp < 0.95:
            itens.append(_ind("P/VP", _dec(pvp), "com desconto", BOM))
        elif pvp > 1.10:
            itens.append(_ind("P/VP", _dec(pvp), "com ágio", ATENCAO))
        else:
            itens.append(_ind("P/VP", _dec(pvp), "próximo do patrimônio", NEUTRO))
        estavel = preco_atrativo.get("estavel") if preco_atrativo else None
        if estavel is None and div is not None and _num(getattr(div, "crescimento_yoy", None)) is not None:
            estavel = div.crescimento_yoy >= -0.10
        if estavel is None:
            itens.append(_ind("Rendimentos", "—", "sem histórico", NEUTRO))
        else:
            itens.append(_ind("Rendimentos", "estáveis" if estavel else "em queda",
                              "queda de até 10%" if estavel else "caíram mais de 10%", BOM if estavel else ATENCAO))
        itens += _vacancia(fund)
        return itens
    itens = [_tendencia(tec), _rsi(tec)]

    def dy_b3(limite_fixo):
        dy = _num(getattr(div, "dy_12m_real", None)) if div else None
        if dy is not None and cdi_liquido_aa:
            return _renda_vs_cdi(dy, cdi_liquido_aa, "Dividend yield 12m")
        return _dy(div, limite_fixo)

    if tipo == "acao":
        itens += [_pl(fund, 15, 25), dy_b3(0.06)]
    elif tipo == "acao_us":
        itens += [_pl(fund, 25, 40), _dy(div, 0.02)]
    elif tipo in ("etf_br", "etf_us"):
        itens.append(dy_b3(0.04) if tipo == "etf_br" else _dy(div, 0.015))
    else:
        itens.append(dy_b3(0.06))
    return itens


def contexto_do_ativo(resultado, precos: pd.Series | None = None,
                      dividendos_fii: pd.Series | None = None, cdi_liquido_aa: float | None = None,
                      valor_patrimonial: pd.Series | None = None, ipca_mensal: pd.Series | None = None,
                      juro_real: float | None = None) -> dict | None:
    """Junta, a partir do resultado de ``analisar_ativo``, o que o card
    mostra: leitura combinada, indicadores, detalhes da pontuação e, para
    FIIs, o preço atrativo de hoje (com os rendimentos de ``dividendos_fii``)."""
    if resultado is None:
        return None
    tipo = getattr(resultado, "tipo", None)
    tec = getattr(resultado, "tec", None)
    pa = None
    if tipo == "fii" and dividendos_fii is not None and len(dividendos_fii):
        serie_precos = precos if precos is not None else getattr(tec, "historico", None)
        if serie_precos is not None:
            try:
                pvp_atual = (getattr(resultado, "fund", None) or {}).get("pvp")
                pa = preco_atrativo_hoje(serie_precos, dividendos_fii, valor_patrimonial, pvp_atual)
            except Exception:
                pa = None
    indicadores = indicadores_contexto(tipo, tec, getattr(resultado, "fund", None),
                                       getattr(resultado, "div", None), pa, cdi_liquido_aa)
    if tipo == "fii":
        div = getattr(resultado, "div", None)
        dy = pa["yield"] if pa else (_num(getattr(div, "dy_12m_real", None)) if div else None)
        indicadores += indicadores_fii_extras(getattr(resultado, "fund", None), dy, dividendos_fii,
                                              ipca_mensal, juro_real)
    return {
        "leitura": getattr(resultado, "leitura_combinada_texto", None),
        "indicadores": indicadores,
        "detalhes_timing": list(getattr(resultado, "detalhes_timing", []) or []),
        "detalhes_renda": list(getattr(resultado, "detalhes_renda", []) or []),
        "preco_atrativo": pa,
        "preco_atrativo_motivo": (motivo_sem_historico(precos if precos is not None else getattr(tec, "historico", None),
                                                       dividendos_fii)
                                  if tipo == "fii" and pa is None else None),
    }


def _nota_sem_grupo(ref: dict) -> str:
    """Nota curta quando não há referência de segmento/setor. O motivo
    detalhado continua em ``ref["motivo_sem_grupo"]``."""
    if ref.get("sem_grupo_por_falha"):
        return "(setor indisponível no momento)"
    return "(sem empresas comparáveis no setor)"


def texto_referencias_pl(ref: dict | None) -> str:
    """Complemento do indicador P/L com as medianas: "segmento Bancos: 7,9 ·
    bolsa: 9,4". Vazio sem referências."""
    if not ref:
        return ""
    partes = []
    g = ref.get("grupo")
    if g and g.get("mediana"):
        partes.append(f"{g['tipo']} {g['nome']}: {_dec(g['mediana'], 1)}")
    b = ref.get("bolsa")
    if b and b.get("mediana"):
        partes.append(f"bolsa: {_dec(b['mediana'], 1)}")
    if not g and ref.get("motivo_sem_grupo"):
        partes.append(_nota_sem_grupo(ref))
    return " · ".join(partes)


FAIXA_PL_EM_LINHA = 0.15  # até 15% acima ou abaixo da referência: "em linha"

REGUA_PL = ("Mediana das empresas com lucro e liquidez; em linha = até 15% de diferença. A leitura "
            "combinada usa a régua fixa (15 e 25).")
FATOR_PL_INFLADO = 3.0  # P/L 3 vezes a referência: lucro de 12 meses deprimido (VALE3, KLBN11 em 11/2026)


def comparar_pl(pl: float, ref: dict | None) -> tuple[str, str, str] | None:
    """(posição, referência, nível) do P/L contra a mediana do segmento/setor
    ou, na falta, da bolsa. Ex.: ("em linha com", "a bolsa (8,6)", NEUTRO)."""
    if not ref or pl is None or pl <= 0:
        return None
    g, b = ref.get("grupo"), ref.get("bolsa")
    if g and g.get("mediana"):
        mediana, nome = g["mediana"], f"o {g['tipo']}"
    elif b and b.get("mediana"):
        mediana, nome = b["mediana"], "a bolsa"
    else:
        return None
    razao = pl / mediana
    if razao <= 1 - FAIXA_PL_EM_LINHA:
        pos, nivel = "abaixo d", BOM
    elif razao > 1 + FAIXA_PL_EM_LINHA:
        pos, nivel = "acima d", ATENCAO
    else:
        pos, nivel = "em linha com", NEUTRO
    if pos.endswith(" d"):  # contração: "abaixo do segmento", "acima da bolsa"
        artigo, resto = nome.split(" ", 1)
        return pos + artigo, f"{resto} ({_dec(mediana, 1)})", nivel
    return pos, f"{nome} ({_dec(mediana, 1)})", nivel


def acrescentar_referencias_pl(ctx: dict | None, ref: dict | None) -> None:
    """Troca a leitura do indicador P/L pela comparação com a referência
    (segmento/setor ou bolsa) e guarda a régua no contexto (in place). Sem
    referência, fica a régua fixa."""
    if not ctx or not ref:
        return
    for ind in ctx.get("indicadores") or []:
        if ind.get("nome") != "P/L" or ind.get("valor") in (None, "—"):
            continue
        pl = _num(str(ind["valor"]).replace(".", "").replace(",", "."))
        comp = comparar_pl(pl, ref)
        if comp is None:
            return
        pos, nome, nivel = comp
        partes = [f"{pos} {nome}"]
        g, b = ref.get("grupo"), ref.get("bolsa")
        mediana_ref = (g or {}).get("mediana") or (b or {}).get("mediana")
        if mediana_ref and pl >= FATOR_PL_INFLADO * mediana_ref:
            partes.append("lucro de 12 meses muito baixo")
        ind["leitura"], ind["nivel"], ind["referencias"] = " · ".join(partes), nivel, ref
        # o chip fica curto; os nomes e a bolsa vão para a linha "Sobre o P/L"
        refs = []
        if g and g.get("mediana"):
            refs.append(f"{g['tipo']} {g['nome']} {_dec(g['mediana'], 1)}")
        if b and b.get("mediana"):
            refs.append(f"bolsa {_dec(b['mediana'], 1)}")
        texto = ("Referência: " + " · ".join(refs) + ". ") if refs else ""
        if not g:
            texto += _nota_sem_grupo(ref).strip("()").capitalize() + ". "
        ctx["regua_pl"] = texto + REGUA_PL
