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
