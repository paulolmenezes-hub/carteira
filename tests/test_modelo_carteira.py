"""O modelo oferecido para download na aba Carteira precisa ser lido pelo
próprio painel sem erros nem avisos."""
from pathlib import Path

import pandas as pd

from carteira_analise.planilha import (NOMES_ABA_OPERACOES, NOMES_ABA_RESUMO, achar_aba, linhas_resumo_por_ticker,
                                       normalizar_aba_operacoes, normalizar_aba_resumo, normalizar_ticker,
                                       operacoes_do_ticker, tipos_da_planilha)

MODELO = Path(__file__).resolve().parent.parent / "modelos" / "modelo_carteira.xlsx"


def _ler(caminho):
    abas = pd.read_excel(caminho, sheet_name=None)
    resumo = achar_aba(abas, NOMES_ABA_RESUMO)
    return (normalizar_aba_resumo(resumo) if resumo is not None else None,
            normalizar_aba_operacoes(achar_aba(abas, NOMES_ABA_OPERACOES)))


def test_modelo_existe_e_tem_as_abas():
    abas = pd.read_excel(MODELO, sheet_name=None)
    assert list(abas) == ["Instruções", "Operações", "IR"]  # sem aba Resumo desde 02/12/2026


def test_modelo_e_lido_sem_avisos():
    resumo, ops = _ler(MODELO)
    tipos, avisos = tipos_da_planilha(resumo, ops)
    assert not avisos
    assert resumo is None
    tickers = {normalizar_ticker(t)[0] for t in ops["ticker"]}
    assert set(tipos) == tickers  # todos com tipo de ativo
    por_ticker = linhas_resumo_por_ticker(resumo)
    ops = ops.assign(_t=[normalizar_ticker(t)[0] for t in ops["ticker"]])
    for ticker in tickers:
        grupo = ops[ops["_t"] == ticker]
        lista, avisos_op, _ = operacoes_do_ticker(por_ticker.get(ticker), grupo if len(grupo) else None)
        assert lista and not avisos_op, (ticker, avisos_op)


def test_gerador_reproduz_o_modelo(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gerar_modelo", Path(__file__).resolve().parent.parent / "scripts" / "gerar_modelo_carteira.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    novo = mod.gerar(tmp_path / "m.xlsx")
    pd.testing.assert_frame_equal(_ler(novo)[1], _ler(MODELO)[1])


def test_aba_ir_do_modelo():
    from carteira_analise.vendas_ir import NOMES_ABA_IR, ler_prejuizos
    abas = pd.read_excel(MODELO, sheet_name=None)
    assert ler_prejuizos(achar_aba(abas, NOMES_ABA_IR)) == {2025: {"acoes": 0.0, "fii": 0.0}}
