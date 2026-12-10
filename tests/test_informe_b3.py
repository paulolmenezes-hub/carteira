import pandas as pd
import pytest

from carteira_analise.informe_b3 import (ano_do_nome, conciliar, ler_proventos_informe, resumo_conciliacao,
                                         ticker_base)


def _informe():
    df = pd.DataFrame({
        "Produto": ["KLBN11", "KLBN11", "BBSE3", "PETR4", "VIVT3", "CPTS11", "CPTS11B", "EGIE3", None, None],
        "Tipo de Evento": ["Dividendo", "Juros Sobre Capital Próprio", "Dividendo", "Rendimento",
                           "Restituição de Capital", "Rendimento", "Rendimento", "Dividendo", None, None],
        "Valor líquido": [355.46, 65.11, 1561.84, 9.70, 246.67, 630.08, 65.70, 419.18, None, "Total"],
    })
    return {"Posição - Ações": pd.DataFrame({"x": [1]}), "Proventos Recebidos": df}


def test_ler_informe():
    inf = ler_proventos_informe(_informe())
    assert len(inf) == 8
    assert set(inf["categoria"]) == {"dividendos", "jcp", "rendimentos", "restituicao"}
    assert inf[inf["produto"] == "CPTS11B"].iloc[0]["ticker"] == "CPTS11"
    assert ler_proventos_informe({"Posição": pd.DataFrame({"a": [1]})}) is None


def test_ticker_base_e_ano():
    assert ticker_base("CPTS11B") == ("CPTS11", True)
    assert ticker_base("KLBN11") == ("KLBN11", False)
    assert ticker_base("PETR4") == ("PETR4", False)
    assert ticker_base("HGCR13") == ("HGCR11", True) and ticker_base("MXRF14") == ("MXRF11", True)
    assert ticker_base("TAEE11") == ("TAEE11", False)
    assert ano_do_nome("relatorio-consolidado-anual-2025.xlsx") == 2025 and ano_do_nome("x.xlsx") is None


def test_conciliar():
    inf = ler_proventos_informe(_informe())
    painel = pd.DataFrame([
        {"ticker": "KLBN11.SA", "dividendos": 256.84, "jcp_bruto": 0, "ir_retido": 0, "jcp_liquido": 0,
         "rendimentos": 0, "amortizacao": 0, "total_liquido": 256.84},
        {"ticker": "BBSE3.SA", "dividendos": 1561.85, "jcp_bruto": 0, "ir_retido": 0, "jcp_liquido": 0,
         "rendimentos": 0, "amortizacao": 0, "total_liquido": 1561.85},
        {"ticker": "CPTS11.SA", "dividendos": 0, "jcp_bruto": 0, "ir_retido": 0, "jcp_liquido": 0,
         "rendimentos": 695.78, "amortizacao": 0, "total_liquido": 695.78},
        {"ticker": "HGLG11.SA", "dividendos": 0, "jcp_bruto": 0, "ir_retido": 0, "jcp_liquido": 0,
         "rendimentos": 528.0, "amortizacao": 0, "total_liquido": 528.0},
    ])
    c = conciliar(inf, painel, {"KLBN11", "BBSE3", "CPTS11", "HGLG11", "PETR4", "VIVT3"}, {"CPTS11", "HGLG11"})
    linha = lambda t, cat: c[(c["ticker"] == t) & (c["categoria"] == cat)].iloc[0]
    assert linha("BBSE3", "dividendos")["situacao"] == "ok"  # 1 centavo de diferença
    assert linha("KLBN11", "dividendos")["situacao"] == "diferente"
    assert linha("KLBN11", "dividendos")["diagnostico"].startswith("faltou no painel")
    assert linha("KLBN11", "jcp")["b3"] == 65.11 and linha("KLBN11", "jcp")["painel"] == 0
    cp = linha("CPTS11", "rendimentos")  # 630,08 + 65,70 do recibo = 695,78
    assert cp["situacao"] == "ok" and "CPTS11B" in cp["diagnostico"]
    assert linha("EGIE3", "dividendos")["situacao"] == "fora"
    assert linha("HGLG11", "rendimentos")["diagnostico"].startswith("não aparece no informe")
    assert linha("EGIE3", "dividendos")["diagnostico"] == "não está na planilha"
    assert linha("PETR4", "atualizacao")["situacao"] == "informativo"
    assert "reduz o custo" in linha("VIVT3", "restituicao")["diagnostico"]
    r = resumo_conciliacao(c)
    assert abs(r["totais"]["dividendos"]["b3"] - (355.46 + 1561.84 + 419.18)) < 1e-9
    assert r["contagem"]["ok"] == 2
    assert abs(r["totais"]["dividendos"]["b3_planilha"] - (355.46 + 1561.84)) < 1e-9  # sem a EGIE3


def test_extrato_de_proventos_recebidos():
    from carteira_analise.informe_b3 import periodo_do_informe
    df = pd.DataFrame({
        "Produto": ["BTLG11 - BTG PACTUAL LOGISTICA FII", "CRI - TRUE SECURITIZADORA S/A",
                    "CXSE3 - CAIXA SEGURIDADE", "Tesouro IPCA+ 2037", None, None],
        "Pagamento": ["25/11/2026", "24/11/2026", "17/11/2026", "16/11/2026", None, None],
        "Tipo de Evento": ["Rendimento", "PAGAMENTO DE JUROS", "Dividendo", "Juros", None, None],
        "Instituição": ["X"] * 4 + [None, None], "Quantidade": [146, 41, 700, 1.76, None, None],
        "Preço unitário": [0.81, 2.39, 0.35, 141.1, None, None],
        "Valor líquido": [118.26, 98.08, 245.0, 248.34, None, "Total"],
    })
    inf = ler_proventos_informe({"Proventos Recebidos": df})
    assert list(inf["ticker"]) == ["BTLG11", "CXSE3"]  # renda fixa e Tesouro fora
    ano, ini, fim = periodo_do_informe(inf)
    assert ano == 2026 and ini == pd.Timestamp("2026-11-17") and fim == pd.Timestamp("2026-11-25")
    assert periodo_do_informe(ler_proventos_informe(_informe())) is None  # consolidado: sem datas


def test_posicao_consolidado_e_conferencia_31_12():
    from carteira_analise.informe_b3 import conferir_posicao, ler_posicao_consolidado
    abas = {
        "Posição - Ações": pd.DataFrame({"Produto": ["a", "b", "c", "d", None],
                                         "Código de Negociação": ["ABCD3", "ABCD3F", "WXYZ4", "NOVO3", None],
                                         "Quantidade": [100, 5, 200, 50, None]}),
        "Posição - Fundos": pd.DataFrame({"Código de Negociação": ["HGCR11", "HGCR13", "FORA11"],
                                          "Quantidade": [10, 2, 7]}),
        "Posição - Renda Fixa": pd.DataFrame({"Código": ["CDB-X"], "Quantidade": [1]}),
        "Proventos Recebidos": pd.DataFrame({"Produto": ["x"]}),
    }
    pos = ler_posicao_consolidado(abas)
    q = dict(zip(pos["ticker"], pos["quantidade"]))
    assert q == {"ABCD3": 105, "WXYZ4": 200, "NOVO3": 50, "HGCR11": 12, "FORA11": 7}
    assert dict(zip(pos["ticker"], pos["classe"]))["HGCR11"] == "FII"
    assert ler_posicao_consolidado({"Proventos Recebidos": pd.DataFrame({"Produto": ["x"]})}) is None
    d = pd.Timestamp
    ops = {
        "ABCD3.SA": [{"data": d("2024-03-01"), "tipo": "compra", "quantidade": 105, "preco": 10.0},
                     {"data": d("2025-12-29"), "tipo": "compra", "quantidade": 20, "preco": 10.0}],  # liquida em jan
        "WXYZ4.SA": [{"data": d("2024-03-01"), "tipo": "compra", "quantidade": 100, "preco": 5.0},
                     {"data": d("2025-05-01"), "tipo": "desdobramento", "quantidade": 0, "preco": 0.0}],
        "VELH3.SA": [{"data": d("2024-03-01"), "tipo": "compra", "quantidade": 50, "preco": 5.0}],
        "HGCR11.SA": [{"data": d("2024-03-01"), "tipo": "compra", "quantidade": 12, "preco": 100.0}],
        "FORA11.SA": [{"data": d("2026-02-01"), "tipo": "compra", "quantidade": 7, "preco": 100.0}],
        "QQQ": [{"data": d("2024-03-01"), "tipo": "compra", "quantidade": 1, "preco": 400.0}],
    }
    c = conferir_posicao(pos, ops, 2025).set_index("ticker")
    assert c.loc["ABCD3", "situacao"] == "ok" and "D+2" in c.loc["ABCD3", "dica"]
    assert c.loc["WXYZ4", "situacao"] == "diferente" and "desdobramento" in c.loc["WXYZ4", "dica"]
    assert c.loc["VELH3", "situacao"] == "ok" and "NOVO3" in c.loc["VELH3", "dica"]  # troca de código
    assert c.loc["HGCR11", "situacao"] == "ok"  # recibo somado ao fundo
    assert c.loc["FORA11", "situacao"] == "fora" and "começa" in c.loc["FORA11", "dica"]
    assert "QQQ" not in c.index


# --- extratos de proventos a receber e junção de extratos de recebidos ---

from carteira_analise.informe_b3 import (juntar_extratos_recebidos, ler_proventos_a_receber, meses_sem_pagamento,
                                         resumo_a_receber)


def _aba_a_receber():
    return pd.DataFrame({
        "Produto": ["KNIP11 - KINEA FII", "CMIG4 - CEMIG", "CMIG4 - CEMIG", "CMIG4 - CEMIG", "CRI - TRUE SEC", None],
        "Tipo": ["Fundo", "PN", "PN", "PN", "-", None],
        "Tipo de Evento": ["RENDIMENTO", "JUROS SOBRE CAPITAL PRÓPRIO", "JUROS SOBRE CAPITAL PRÓPRIO", "DIVIDENDO",
                           "PAGAMENTO DE JUROS", None],
        "Previsão de pagamento": ["11/12/2026", "30/12/2026", "30/12/2026", "30/12/2026", "24/12/2026", None],
        "Instituição": ["X"] * 5 + [None],
        "Quantidade": [38, 1000, 1000, 1000, 41, None],
        "Preço unitário": [1, 0.1, 0.1, 0.12, 2, "Total líquido"],
        "Valor líquido": [38.0, 100.64, 89.84, 118.17, 98.0, 444.65],
    })


def test_a_receber_le_o_extrato_e_soma_linhas_iguais():
    abas = {"Proventos a Receber": _aba_a_receber()}
    ar = ler_proventos_a_receber(abas)
    assert list(ar["ticker"]) == ["KNIP11", "CMIG4", "CMIG4", "CMIG4"]  # CRI e linha de total fora
    assert ar.loc[0, "pagamento"] == pd.Timestamp("2026-12-11")
    r = resumo_a_receber(ar)
    jcp = r[(r["ticker"] == "CMIG4") & (r["categoria"] == "jcp")]
    assert len(jcp) == 1 and jcp["valor"].iloc[0] == pytest.approx(190.48)
    assert len(r) == 3
    # não é lido como extrato de proventos recebidos (nem como consolidado)
    assert ler_proventos_informe(abas) is None


def test_a_receber_none_para_outros_arquivos():
    abas = {"Proventos Recebidos": pd.DataFrame({"Produto": ["KNIP11 - X"], "Pagamento": ["13/11/2026"],
                                                 "Tipo de Evento": ["Rendimento"], "Valor líquido": [26.98]})}
    assert ler_proventos_a_receber(abas) is None
    assert ler_proventos_informe(abas) is not None


def _extrato(linhas):
    return ler_proventos_informe({"Proventos Recebidos": pd.DataFrame(
        linhas, columns=["Produto", "Pagamento", "Tipo de Evento", "Valor líquido"])})


def test_juntar_extratos_sem_repetir():
    ano = _extrato([["KNIP11 - X", "13/01/2026", "Rendimento", 30.0],
                    ["HGLG11 - Y", "16/11/2026", "Rendimento", 99.45],
                    ["HGLG11 - Y", "16/11/2026", "Rendimento", 99.45]])  # duas linhas iguais no mesmo arquivo
    mes = _extrato([["HGLG11 - Y", "16/11/2026", "Rendimento", 99.45],
                    ["HGLG11 - Y", "16/11/2026", "Rendimento", 99.45],
                    ["BBDC3 - Z", "01/12/2026", "Juros Sobre Capital Próprio", 7.12]])
    j = juntar_extratos_recebidos([ano, mes])
    assert len(j) == 4
    assert j["valor"].sum() == pytest.approx(30 + 2 * 99.45 + 7.12)
    assert j["pagamento"].is_monotonic_increasing


def test_meses_sem_pagamento():
    j = _extrato([["KNIP11 - X", "13/01/2026", "Rendimento", 30.0],
                  ["KNIP11 - X", "13/04/2026", "Rendimento", 30.0]])
    assert [str(m) for m in meses_sem_pagamento(j)] == ["2026-02", "2026-03"]


def test_conciliar_explica_falta_do_fundamentus():
    informe = _extrato([["JURO11 - X", "16/11/2026", "Rendimento", 565.0],
                        ["CMIG4 - Y", "30/06/2026", "Juros Sobre Capital Próprio", 279.14],
                        ["ABCB4 - Z", "11/02/2026", "Juros Sobre Capital Próprio", 100.0]])
    painel = pd.DataFrame([{"ticker": "ABCB4.SA", "dividendos": 0.0, "jcp_liquido": 50.0, "rendimentos": 0.0,
                            "amortizacao": 0.0}])
    c = conciliar(informe, painel, {"JURO11", "CMIG4", "ABCB4"}, {"JURO11"}, sem_dados={"JURO11"}, sem_data={"CMIG4"})
    d = dict(zip(c["ticker"], c["diagnostico"]))
    assert "não respondeu" in d["JURO11"]
    assert "data de pagamento" in d["CMIG4"]
    assert d["ABCB4"].startswith("faltou no painel")
