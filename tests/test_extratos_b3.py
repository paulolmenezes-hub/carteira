import pandas as pd
import pytest

from carteira_analise.extratos_b3 import (codigo_do_ativo, juntar_com_planilha, operacoes_dos_extratos,
                                          operacoes_para_analise, posicoes_negativas)


def _neg(linhas):
    return {"negociacao": pd.DataFrame(linhas, columns=["Data do Negócio", "Tipo de Movimentação", "Mercado",
                                                        "Prazo/Vencimento", "Instituição", "Código de Negociação",
                                                        "Quantidade", "Preço", "Valor"])}


def _mov(linhas):
    return {"movimentacao": pd.DataFrame(linhas, columns=["Entrada/Saída", "Data", "Movimentação", "Produto",
                                                          "Instituição", "Quantidade", "Preço unitário",
                                                          "Valor da Operação"])}


V, F = "Mercado à Vista", "Mercado Fracionário"


def _planilha(linhas):
    return pd.DataFrame(linhas, columns=["ticker", "tipo", "quantidade", "preco", "data", "tipo_ativo"]).assign(
        data=lambda d: pd.to_datetime(d["data"]))


def test_codigo_do_ativo():
    assert codigo_do_ativo("VALE3F") == ("VALE3", "ativo")
    assert codigo_do_ativo("HGCR13 - CSHG") == ("HGCR11", "recibo")
    assert codigo_do_ativo("TGAR12") == ("TGAR11", "direito")
    assert codigo_do_ativo("ABCB2") == ("ABCB4", "direito")
    assert codigo_do_ativo("RRRP9") == ("RRRP3", "recibo")
    assert codigo_do_ativo("CDB BANCO X")[0] is None


def test_extratos_viram_operacoes_e_arquivos_sobrepostos_nao_duplicam():
    neg = _neg([["10/01/2024", "Compra", V, "-", "X", "ABCD3", 100, 10.0, 1000.0],
                ["10/01/2024", "Compra", F, "-", "X", "ABCD3F", 5, 10.4, 52.0],
                ["15/03/2024", "Venda", V, "-", "X", "ABCD3", 50, 12.0, 600.0],
                ["15/03/2024", "Compra", "Renda Fixa", "-", "X", "CDB", 1, 1000.0, 1000.0]])
    mov = _mov([["Credito", "01/02/2024", "Bonificação em Ativos", "ABCD3 - ABCD SA", "X", 10.5, "-", "-"],
                ["Credito", "01/04/2024", "Desdobro", "ABCD3 - ABCD SA", "X", 65.5, "-", "-"],
                ["Credito", "02/05/2024", "Grupamento", "ABCD3 - ABCD SA", "X", 13.1, "-", "-"],
                ["Credito", "03/05/2024", "Leilão de Fração", "ABCD3 - ABCD SA", "X", 0.1, 20.0, 2.0],
                ["Credito", "10/05/2024", "Restituição de Capital", "ABCD3 - ABCD SA", "X", 13.0, 0.5, 6.5],
                ["Debito", "01/06/2024", "Direitos de Subscrição - Exercido", "ABCD1 - ABCD SA", "X", 3, "-", "-"],
                ["Credito", "02/06/2024", "Direitos Exercidos", "ABCD1 - ABCD SA", "X", 3, "-", "-"],  # estorno
                ["Debito", "03/06/2024", "Direitos de Subscrição - Exercido", "ABCD1 - ABCD SA", "X", 3, "-", "-"],
                ["Credito", "05/06/2024", "Rendimento", "ABCD3 - ABCD SA", "X", 13, 1.0, 13.0],
                ["Credito", "06/06/2024", "Incorporação", "ABCD3 - ABCD SA", "X", 5, "-", "-"]])
    ex = operacoes_dos_extratos([neg, neg, mov])  # o mesmo extrato de negociação duas vezes
    ops = ex["ops"]
    compra = ops[(ops.tipo == "compra") & (ops.origem == "B3 – negociação")].iloc[0]
    assert compra.quantidade == 105 and compra.preco == pytest.approx(1052 / 105)
    assert len(ops[ops.tipo == "venda"]) == 2  # venda + leilão de fração
    grup = ops[ops.tipo == "grupamento"].iloc[0]
    assert grup.quantidade == pytest.approx(105 + 10.5 - 50 + 65.5 - 13.1)  # posição antes − quantidade nova
    assert ops[ops.tipo == "restituicao"].iloc[0].preco == pytest.approx(0.5)
    sub = ops[ops.origem.str.contains("subscrição")]
    assert len(sub) == 1 and pd.isna(sub.iloc[0].preco) and sub.iloc[0].ticker == "ABCD3"
    assert any("Incorporação" in a for a in ex["avisos"])
    assert ex["periodo"] == (pd.Timestamp("2024-01-10"), pd.Timestamp("2024-03-15"))


def test_planilha_prevalece_e_so_entra_o_que_falta():
    neg = _neg([["10/01/2024", "Compra", V, "-", "X", "ABCD3", 100, 10.0, 1000.0],
                ["15/03/2024", "Venda", V, "-", "X", "ABCD3", 50, 12.0, 600.0],
                ["20/03/2024", "Compra", V, "-", "X", "ABCD3", 30, 11.0, 330.0],    # falta na planilha
                ["05/01/2023", "Compra", V, "-", "X", "WXYZ4", 10, 5.0, 50.0],     # antes do início na planilha
                ["10/02/2024", "Compra", V, "-", "X", "WXYZ4", 20, 6.0, 120.0],
                ["10/04/2024", "Compra", V, "-", "X", "NOVO3", 40, 2.0, 80.0],     # ativo fora da planilha, aberto
                ["10/02/2020", "Compra", V, "-", "X", "VELH3", 40, 2.0, 80.0],     # fora da planilha, encerrado antigo
                ["10/03/2020", "Venda", V, "-", "X", "VELH3", 40, 3.0, 120.0]])
    pl = _planilha([["ABCD3.SA", "Compra", 100, 10.05, "2024-01-12", "Ação"],   # 2 dias depois (liquidação)
                    ["ABCD3.SA", "Venda", 40, 12.0, "2024-03-15", "Ação"],      # quantidade diferente
                    ["WXYZ4.SA", "Compra", 30, 5.5, "2024-01-01", "Ação"],      # posição inicial resumida
                    ["WXYZ4.SA", "Compra", 20, 6.6, "2024-02-10", "Ação"]])     # preço 10% acima
    ex = operacoes_dos_extratos([neg], pl)
    j = juntar_com_planilha(pl, ex, tipos_conhecidos={"NOVO3": "Ação"}, hoje=pd.Timestamp("2024-12-01"))
    add = j["adicionadas"]
    assert set(zip(add.ticker, add.quantidade)) == {("ABCD3", 30), ("NOVO3", 40)}
    assert add.set_index("ticker").loc["NOVO3", "tipo_ativo"] == "Ação"
    assert j["antes_da_planilha"] == 1 and j["encerrados_fora"] == ["VELH3"]
    o_que = {d["o_que"].split(":")[0] for d in j["diferencas"]}
    assert o_que == {"quantidade diferente", "preço diferente"}
    assert len(j["operacoes"]) == 4 + 2
    # só a B3: tudo o que está aberto ou foi encerrado recentemente
    j0 = juntar_com_planilha(None, ex, hoje=pd.Timestamp("2024-12-01"))
    assert set(j0["adicionadas"].ticker) == {"ABCD3", "WXYZ4", "NOVO3"}
    assert "confira o Tipo Ativo" in j0["adicionadas"].iloc[0].atencao


def test_posicao_anterior_ao_extrato_e_troca_de_codigo():
    neg = _neg([["10/02/2024", "Venda", V, "-", "X", "ANTG3", 100, 10.0, 1000.0],    # tinha antes do extrato
                ["10/03/2024", "Compra", V, "-", "X", "ANTG3", 50, 9.0, 450.0],
                ["01/04/2024", "Compra", V, "-", "X", "MBLY3", 1500, 2.0, 3000.0],
                ["01/06/2025", "Venda", V, "-", "X", "TOKY3", 1500, 1.0, 1500.0]])
    ex = operacoes_dos_extratos([neg])
    j = juntar_com_planilha(None, ex, hoje=pd.Timestamp("2025-12-01"))
    add = j["adicionadas"]
    inicial = add[add.origem == "posição anterior ao extrato da B3"].iloc[0]
    assert inicial.ticker == "ANTG3" and inicial.quantidade == 100 and pd.isna(inicial.preco)
    assert "MBLY3" not in set(add.ticker) and len(add[add.ticker == "TOKY3"]) == 2
    assert j["trocas"] and j["trocas"][0]["b3"] == "MBLY3"
    analise, n0 = operacoes_para_analise(j["operacoes"])
    assert n0 == 1 and posicoes_negativas(analise) == []


def test_linha_da_b3_nao_deixa_planilha_negativa():
    mov = _mov([["Credito", "21/01/2025", "Leilão de Fração", "BTHF11 - FII", "X", 0.02, 7.55, 0.17]])
    pl = _planilha([["BTHF11.SA", "Compra", 700, 10.0, "2024-11-07", "FII"],
                    ["BTHF11.SA", "Venda", 700, 8.0, "2025-07-21", "FII"]])
    j = juntar_com_planilha(pl, operacoes_dos_extratos([mov], pl))
    assert j["adicionadas"].empty and "não entrou" in j["diferencas"][0]["o_que"]


def test_planilha_montada_volta_para_o_painel():
    import io
    from carteira_analise.extratos_b3 import planilha_montada_xlsx
    from carteira_analise.planilha import NOMES_ABA_OPERACOES, achar_aba, normalizar_aba_operacoes
    from carteira_analise.vendas_ir import NOMES_ABA_IR, ler_prejuizos
    neg = _neg([["10/02/2024", "Venda", V, "-", "X", "ANTG3", 100, 10.0, 1000.0],
                ["10/03/2024", "Compra", V, "-", "X", "ANTG3", 50, 9.0, 450.0]])
    pl = _planilha([["ABCD3.SA", "Compra", 100, 10.0, "2024-01-12", "Ação"]])
    j = juntar_com_planilha(pl, operacoes_dos_extratos([neg], pl), hoje=pd.Timestamp("2024-12-01"))
    dados = planilha_montada_xlsx(j["operacoes"], {2023: {"acoes": 100.0, "fii": 5.0}}, hoje=pd.Timestamp("2024-12-01"))
    abas = pd.read_excel(io.BytesIO(dados), sheet_name=None)
    assert list(abas) == ["Instruções", "Operações", "IR"]
    ops = normalizar_aba_operacoes(achar_aba(abas, NOMES_ABA_OPERACOES))
    assert len(ops) == 4 and ops["data"].is_monotonic_increasing
    assert ler_prejuizos(achar_aba(abas, NOMES_ABA_IR)) == {2023: {"acoes": 100.0, "fii": 5.0}}
    inicial = abas["Operações"][abas["Operações"]["Origem"] == "posição anterior ao extrato da B3"].iloc[0]
    assert pd.isna(inicial["Preço"]) and "preencha" in inicial["O que fazer"]
