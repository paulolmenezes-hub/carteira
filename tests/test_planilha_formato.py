import io

import pandas as pd

from carteira_analise.planilha import problema_no_formato


def test_formatos_aceitos_e_recusados():
    buf = io.BytesIO()
    pd.DataFrame({"a": [1]}).to_excel(buf, index=False)
    assert problema_no_formato(buf.getvalue(), "carteira.xlsx") is None
    assert problema_no_formato(buf.getvalue(), "sem_extensao") is None  # vale o conteúdo, não o nome
    assert "antigo (.xls)" in problema_no_formato(b"\xd0\xcf\x11\xe0" + b"0" * 10, "c.xls")
    assert "Planilha Google" in problema_no_formato(b'{"url": "https://docs.google.com/spreadsheets/d/x"}', "c.gsheet")
    assert "CSV" in problema_no_formato(b"ticker;qtd\nVALE3;10", "c.csv")
    assert "não é uma planilha" in problema_no_formato(b"%PDF-1.4", "c.pdf")
