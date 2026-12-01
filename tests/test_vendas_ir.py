import pandas as pd

from carteira_analise.vendas_ir import resumo_mensal, situacao_do_mes, vendas_de_acoes


def _ops():
    return {
        "VALE3.SA": [{"tipo": "compra", "quantidade": 300, "preco": 60.0, "data": "2026-01-10"},
                     {"tipo": "venda", "quantidade": 200, "preco": 70.0, "data": "2026-03-05"},   # 14.000
                     {"tipo": "venda", "quantidade": 100, "preco": 72.0, "data": "2026-11-20"}],  # 7.200
        "PETR4.SA": [{"tipo": "compra", "quantidade": 500, "preco": 30.0, "data": "2026-03-10"},
                     {"tipo": "venda", "quantidade": 300, "preco": 32.0, "data": "2026-03-10"}],  # 9.600, mesmo dia
        "HGLG11.SA": [{"tipo": "venda", "quantidade": 100, "preco": 160.0, "data": "2026-03-12"}],  # FII: fora
    }


def test_vendas_e_resumo():
    v = vendas_de_acoes(_ops(), {"VALE3.SA", "PETR4.SA"})
    assert len(v) == 3 and "HGLG11.SA" not in set(v["ticker"])
    r = resumo_mensal(v)
    marco = r[r["mes"] == pd.Period("2026-03", "M")].iloc[0]
    assert marco["total"] == 23_600 and marco["acima"] and marco["folga"] == 0
    assert marco["mesmo_dia"] == ["PETR4.SA"] and list(marco["ativos"]) == ["VALE3.SA", "PETR4.SA"]
    nov = r[r["mes"] == pd.Period("2026-11", "M")].iloc[0]
    assert not nov["acima"] and nov["folga"] == 12_800
    assert list(r["mes"]) == [pd.Period("2026-11", "M"), pd.Period("2026-03", "M")]  # mais recente primeiro


def test_situacao_do_mes():
    r = resumo_mensal(vendas_de_acoes(_ops(), {"VALE3.SA", "PETR4.SA"}))
    s = situacao_do_mes(r, pd.Period("2026-11", "M"))
    assert s["total"] == 7_200 and s["folga"] == 12_800 and abs(s["uso"] - 0.36) < 1e-9
    vazio = situacao_do_mes(r, pd.Period("2026-12", "M"))
    assert vazio["total"] == 0 and vazio["folga"] == 20_000 and not vazio["acima"]
    assert situacao_do_mes(resumo_mensal(pd.DataFrame()), pd.Period("2026-12", "M"))["folga"] == 20_000


def test_resultado_e_apuracao_com_prejuizo():
    from carteira_analise.vendas_ir import apuracao_mensal, resultados_das_vendas
    ops = {
        "BBAS3.SA": [{"tipo": "compra", "quantidade": 1000, "preco": 20.0, "data": "2025-01-10"},
                     {"tipo": "venda", "quantidade": 1000, "preco": 25.0, "data": "2026-06-15"}],  # +5.000, 25 mil
        "PETR4.SA": [{"tipo": "compra", "quantidade": 100, "preco": 40.0, "data": "2025-01-10"},
                     {"tipo": "venda", "quantidade": 100, "preco": 30.0, "data": "2026-03-10"}],   # −1.000, mês isento
        "VALE3.SA": [{"tipo": "compra", "quantidade": 100, "preco": 50.0, "data": "2025-01-10"},
                     {"tipo": "desdobramento", "quantidade": 100, "preco": None, "data": "2025-06-01"},
                     {"tipo": "venda", "quantidade": 100, "preco": 30.0, "data": "2026-04-10"}],  # pm 25: +500 isento
        "HGLG11.SA": [{"tipo": "compra", "quantidade": 10, "preco": 160.0, "data": "2025-01-10"},
                      {"tipo": "venda", "quantidade": 10, "preco": 150.0, "data": "2026-07-09"}],  # −100
    }
    r = resultados_das_vendas(ops, {"BBAS3.SA": "acao", "PETR4.SA": "acao", "VALE3.SA": "acao", "HGLG11.SA": "fii"})
    assert dict(zip(r["ticker"], r["resultado"].round(2))) == {"PETR4.SA": -1000.0, "VALE3.SA": 500.0,
                                                                 "BBAS3.SA": 5000.0, "HGLG11.SA": -100.0}
    a = apuracao_mensal(r, 2026, prejuizo_acoes=3000.0, prejuizo_fii=200.0).set_index("mes")
    mar, abr, jun, jul = (a.loc[pd.Period(f"2026-{m:02d}", "M")] for m in (3, 4, 6, 7))
    assert mar["prejuizo_final"] == 4000.0                 # perda em mês isento soma ao prejuízo
    assert abr["isento"] and abr["prejuizo_final"] == 4000.0  # ganho isento não consome prejuízo
    assert jun["acima_limite"] and jun["base"] == 1000.0 and abs(jun["imposto"] - 150.0) < 1e-9
    assert jun["prejuizo_final"] == 0.0
    assert jul["prejuizo_fii_final"] == 300.0 and jul["imposto_fii"] == 0.0


def test_ler_prejuizos_da_aba_ir():
    from carteira_analise.vendas_ir import ler_prejuizos
    df = pd.DataFrame({"Ano": [2024, "2025", None], "Prejuízo ações (mercado à vista)": [40000.0, "49.127,19", None],
                       "Prejuízo FIIs": [None, 21232.4, 5]})
    assert ler_prejuizos(df) == {2024: {"acoes": 40000.0, "fii": 0.0}, 2025: {"acoes": 49127.19, "fii": 21232.4}}
    assert ler_prejuizos(None) == {} and ler_prejuizos(pd.DataFrame({"x": [1]})) == {}
