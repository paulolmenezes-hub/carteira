"""Gera modelos/modelo_carteira.xlsx, o arquivo que a aba Carteira oferece
para download: abas Instruções, Operações e IR. Exemplos tirados da carteira
do usuário-piloto (Base Operações, 18/11/2026), com as vendas em quantidade
positiva. Rodar: python scripts/gerar_modelo_carteira.py"""
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SAIDA = Path(__file__).resolve().parent.parent / "modelos" / "modelo_carteira.xlsx"

# Formato de uma aba só (02/12/2026): cada compra, venda ou evento é uma linha. A antiga aba Resumo
# (primeira compra de cada ativo) virou compra comum; planilhas antigas com Resumo continuam sendo lidas.
OPERACOES = [
    ("HGLG11.SA", "Compra", 20, 142.97, date(2019, 7, 24), "FII"),
    ("HGCR11.SA", "Compra", 49, 108.54, date(2019, 9, 4), "FII"),
    ("HGCR11.SA", "Compra", 17, 110.05, date(2019, 12, 18), "FII"),
    ("HGLG11.SA", "Compra", 9, 155.37, date(2020, 7, 30), "FII"),
    ("HGLG11.SA", "Venda", 29, 172.40, date(2021, 4, 1), "FII"),  # zera a posição: exemplo de encerrada
    ("VALE3.SA", "Compra", 33, 78.28, date(2021, 12, 20), "Ação"),
    ("VALE3.SA", "Compra", 32, 82.99, date(2022, 5, 4), "Ação"),
    ("BRK-B", "Compra", 1.25, 318.98, date(2023, 5, 25), "Ação"),
    ("IAU", "Compra", 5.41004, 36.97, date(2023, 5, 25), "ETF"),
    ("NOBL", "Compra", 2.14184, 93.38, date(2023, 6, 20), "ETF"),
    ("NOBL", "Compra", 1.08454, 92.20, date(2023, 6, 22), "ETF"),
    ("NOBL", "Desdobramento", 3.22638, None, date(2026, 5, 28), "ETF"),  # 1 para 2: +1 cota por cota
    ("VALE3.SA", "Venda", 40, 72.24, date(2026, 8, 13), "Ação"),
    ("POSB11.SA", "Compra", 29, 106.51, date(2026, 9, 10), "ETF"),
    ("POSB11.SA", "Compra", 25, 106.87, date(2026, 9, 17), "ETF"),
    ("SCVB11.SA", "Compra", 70, 76.43, date(2026, 10, 26), "ETF"),
]

INSTRUCOES = [
    ("Como preencher", "titulo"),
    ("1. Apague os exemplos. Mantenha os nomes das abas e dos cabeçalhos.", None),
    ("2. Aba Operações: cada compra, venda ou evento é uma linha (Ticker, Tipo, Quantidade, Preço, Data, Tipo "
     "Ativo). Se você só sabe a posição de hoje, lance uma Compra com a quantidade, o preço médio e a data de "
     "entrada: a análise começa nessa data.", None),
    ("3. Quantidades e preços sempre positivos. Data do negócio (não a da liquidação), em dd/mm/aaaa.", None),
    ("4. Eventos, sempre com data e com a quantidade que mudou:\n"
     "   • Desdobramento (ações recebidas) e Grupamento (ações que deixaram de existir): deixe o preço em branco. "
     "O painel calcula o novo preço médio sozinho (custo total ÷ nova quantidade), porque o custo total não muda.\n"
     "   • Bonificação (ações recebidas): preencha o preço com o CUSTO ATRIBUÍDO por ação, que vale para o IR. "
     "Onde achar: no fato relevante ou aviso aos acionistas da empresa sobre a bonificação (site de Relações com "
     "Investidores ou rad.cvm.gov.br), procurando por \"custo atribuído\" ou \"custo unitário\". Em units, "
     "multiplique pelo número de ações da unit (ex.: KLBN11 = 5 ações). Sem o valor, deixe 0 e corrija depois.\n"
     "   • Fração vendida em leilão: lance como Venda, com o valor recebido.\n"
     "   • Restituição de capital (em FII, amortização): quantidade = ações que você tinha na data; preço = valor "
     "devolvido por ação. Não muda a quantidade, só reduz o preço médio.", None),
    ("5. Ticker: B3 com ou sem .SA (VALE3 ou VALE3.SA); EUA como no Yahoo Finance (BRK-B, NOBL). Recibo de "
     "subscrição de FII (XPML13, HGCR14...) pode ser lançado com o código do fundo (XPML11).", None),
    ("6. Tipo Ativo: Ação, FII ou ETF. Preços em reais (B3) ou dólares (EUA).", None),
    ("7. Aba IR (opcional): o prejuízo a compensar em 31/12 de cada ano, da sua declaração (ficha Renda Variável: "
     "ações no mercado à vista, operações comuns; FIIs, linha DEZ). O painel usa o do ano anterior na apuração.", None),
    ("", None),
    ("A planilha enviada fica só na sua sessão do navegador: não é gravada no servidor.", "nota"),
]
_ALTURAS = {3: 32, 5: 140, 6: 32, 8: 32}  # linhas com quebra de texto


def _aba(ws, cabecalho, linhas, larguras, formatos):
    ws.append(cabecalho)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1E3A8A")
        c.alignment = Alignment(horizontal="center")
    for linha in linhas:
        ws.append(linha)
    for i, largura in enumerate(larguras):
        ws.column_dimensions[chr(65 + i)].width = largura
    for col, fmt in formatos.items():
        for cel in ws[col][1:]:
            cel.number_format = fmt
    ws.freeze_panes = "A2"


def gerar(saida: Path = SAIDA) -> Path:
    wb = Workbook()
    ops = wb.active
    ops.title = "Operações"
    _aba(ops, ["Ticker", "Tipo", "Quantidade", "Preço", "Data", "Tipo Ativo"], OPERACOES,
         [14, 15, 12, 12, 12, 12], {"D": "#,##0.00", "E": "DD/MM/YYYY"})

    tipo_ativo_ops = DataValidation(type="list", formula1='"Ação,FII,ETF"', allow_blank=True)
    ops.add_data_validation(tipo_ativo_ops)
    tipo_ativo_ops.add("F2:F2000")
    tipo_op = DataValidation(type="list", formula1='"Compra,Venda,Bonificação,Desdobramento,Grupamento,Restituição de capital"',
                             allow_blank=True)
    ops.add_data_validation(tipo_op)
    tipo_op.add("B2:B2000")

    ir = wb.create_sheet("IR")
    _aba(ir, ["Ano", "Prejuízo ações", "Prejuízo FIIs"], [(2025, 0, 0)], [10, 18, 18],
         {"B": "#,##0.00", "C": "#,##0.00"})

    instr = wb.create_sheet("Instruções", 0)  # primeira aba: é o que o usuário vê ao abrir
    instr.column_dimensions["A"].width = 112
    for texto, estilo in INSTRUCOES:
        instr.append([texto or None])
        linha = instr.max_row
        cel = instr.cell(linha, 1)
        cel.alignment = Alignment(wrap_text=True, vertical="top")
        if estilo == "titulo":
            cel.font = Font(bold=True, size=13, color="1E3A8A")
        elif estilo == "nota":
            cel.font = Font(italic=True, color="4B5563")
        if linha in _ALTURAS:
            instr.row_dimensions[linha].height = _ALTURAS[linha]
    wb.active = 0
    saida.parent.mkdir(parents=True, exist_ok=True)
    wb.save(saida)
    return saida


if __name__ == "__main__":
    print(gerar())
