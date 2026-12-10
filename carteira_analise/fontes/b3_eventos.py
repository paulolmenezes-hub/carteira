"""Eventos corporativos publicados pela B3 (dados públicos de empresas e
fundos listados): subscrições, com o preço de emissão.

Serviço usado pela própria página de cada empresa/fundo no site da B3:
- empresas: ``listedCompaniesProxy/CompanyCall/GetListedSupplementCompany/<base64>``
  com {"issuingCompany": "ITSA", "language": "pt-br"};
- fundos (FII): ``fundsProxy/fundsCall/GetListedSupplementFunds/<base64>``
  com {"cnpj": "0", "identifierFund": "XPML", "typeFund": 7}.

A B3 mantém só as emissões mais recentes de cada emissor (na prática, os
últimos 1 a 3 anos). O custo atribuído de bonificação NÃO vem (só o fator).
"""
from __future__ import annotations

import base64
import json
import urllib.request

import pandas as pd

BASE = "https://sistemaswebb3-listados.b3.com.br"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def _b64(obj: dict) -> str:
    return base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()


def _get_json(caminho: str, timeout: float = 12):
    req = urllib.request.Request(BASE + caminho, headers={
        "User-Agent": _USER_AGENT, "Accept": "application/json, text/plain, */*",
        "Accept-Language": "pt-BR,pt;q=0.9", "Referer": BASE + "/listedCompaniesPage/"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        corpo = resp.read().decode("utf-8").strip()
    return json.loads(corpo) if corpo else None  # emissor sem página (ex.: código antigo): nada a sugerir


def _num(txt) -> float | None:
    try:
        return float(str(txt).replace(".", "").replace(",", "."))
    except (TypeError, ValueError):
        return None


def _data(txt) -> pd.Timestamp | None:
    txt = str(txt or "").strip()
    if not txt or txt.startswith("31/12/9999"):
        return None
    d = pd.to_datetime(txt, dayfirst=True, errors="coerce")
    return None if pd.isna(d) else pd.Timestamp(d)


def ler_subscricoes(dados) -> list[dict]:
    """Lista "subscriptions" do JSON da B3 -> [{isin, preco, percentual,
    data_com, data_subscricao, periodo_inicio, periodo_fim}]."""
    if isinstance(dados, list):
        dados = dados[0] if dados else {}
    saida = []
    for s in (dados or {}).get("subscriptions") or []:
        preco = _num(s.get("priceUnit"))
        if not preco:
            continue
        periodo = str(s.get("tradingPeriod") or "").split(" a ")
        saida.append({"isin": str(s.get("isinCode") or ""), "preco": preco, "percentual": _num(s.get("percentage")),
                      "data_com": _data(s.get("lastDatePrior")), "data_subscricao": _data(s.get("subscriptionDate")),
                      "periodo_inicio": _data(periodo[0]) if periodo else None,
                      "periodo_fim": _data(periodo[1]) if len(periodo) > 1 else None})
    return saida


def buscar_subscricoes(emissor: str, fundo: bool, timeout: float = 12) -> list[dict]:
    """Subscrições publicadas pela B3 para o emissor (4 letras: "ITSA",
    "XPML"). Levanta exceção se a B3 não responder (quem chama decide)."""
    emissor = emissor.strip().upper()[:4]
    if fundo:
        dados = _get_json("/fundsProxy/fundsCall/GetListedSupplementFunds/"
                          + _b64({"cnpj": "0", "identifierFund": emissor, "typeFund": 7}), timeout)
    else:
        dados = _get_json("/listedCompaniesProxy/CompanyCall/GetListedSupplementCompany/"
                          + _b64({"issuingCompany": emissor, "language": "pt-br"}), timeout)
    return ler_subscricoes(dados)
