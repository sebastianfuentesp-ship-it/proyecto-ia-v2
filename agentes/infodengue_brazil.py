# -*- coding: utf-8 -*-
"""
Utilidades para integrar InfoDengue Brasil como fuente externa real.

La unidad objetivo del proyecto es ADM1 (estado). InfoDengue expone datos por
municipio; aqui se usa la capital de cada estado como proxy de vigilancia
epidemiologica, siempre con rezagos en Agente 2 para evitar data leakage.
"""

import os
import time

import pandas as pd
import requests


CAPITALES_BRASIL = {
    "ACRE": (1200401, "Rio Branco"),
    "ALAGOAS": (2704302, "Maceio"),
    "AMAPA": (1600303, "Macapa"),
    "AMAZONAS": (1302603, "Manaus"),
    "BAHIA": (2927408, "Salvador"),
    "CEARA": (2304400, "Fortaleza"),
    "DISTRITO FEDERAL": (5300108, "Brasilia"),
    "ESPIRITO SANTO": (3205309, "Vitoria"),
    "GOIAS": (5208707, "Goiania"),
    "MARANHAO": (2111300, "Sao Luis"),
    "MATO GROSSO": (5103403, "Cuiaba"),
    "MATO GROSSO DO SUL": (5002704, "Campo Grande"),
    "MINAS GERAIS": (3106200, "Belo Horizonte"),
    "PARA": (1501402, "Belem"),
    "PARAIBA": (2507507, "Joao Pessoa"),
    "PARANA": (4106902, "Curitiba"),
    "PERNAMBUCO": (2611606, "Recife"),
    "PIAUI": (2211001, "Teresina"),
    "RIO DE JANEIRO": (3304557, "Rio de Janeiro"),
    "RIO GRANDE DO NORTE": (2408102, "Natal"),
    "RIO GRANDE DO SUL": (4314902, "Porto Alegre"),
    "RONDONIA": (1100205, "Porto Velho"),
    "RORAIMA": (1400100, "Boa Vista"),
    "SANTA CATARINA": (4205407, "Florianopolis"),
    "SAO PAULO": (3550308, "Sao Paulo"),
    "SERGIPE": (2800308, "Aracaju"),
    "TOCANTINS": (1721000, "Palmas"),
}


INFODENGUE_NUMERIC_COLS = [
    "casos_est",
    "casos",
    "casprov",
    "p_inc100k",
    "Rt",
    "p_rt1",
    "nivel",
    "nivel_inc",
    "receptivo",
    "transmissao",
    "notif_accum_year",
    "tempmin",
    "tempmed",
    "tempmax",
    "umidmin",
    "umidmed",
    "umidmax",
]


def descargar_infodengue_capitales(output_path, ew_start="201401", ew_end="202252"):
    if os.path.exists(output_path):
        return pd.read_csv(output_path)

    rows = []
    for estado, (geocode, capital) in CAPITALES_BRASIL.items():
        params = {
            "geocode": str(geocode),
            "disease": "dengue",
            "format": "json",
            "ew_start": ew_start,
            "ew_end": ew_end,
        }
        response = requests.get("https://info.dengue.mat.br/api/alertcity", params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        print(f"   [InfoDengue] {estado} / {capital}: {len(data)} semanas")
        for item in data:
            item = dict(item)
            item["iso_a0"] = "BRA"
            item["adm_1_name"] = estado
            item["capital_geocode"] = geocode
            item["capital_name"] = capital
            rows.append(item)
        time.sleep(0.2)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def infodengue_semanal_a_mensual(df_weekly):
    if df_weekly is None or df_weekly.empty:
        return pd.DataFrame(columns=["iso_a0", "adm_1_name", "ano", "mes"])

    df = df_weekly.copy()
    df["date"] = pd.to_datetime(df["data_iniSE"], unit="ms")
    df["ano"] = df["date"].dt.year
    df["mes"] = df["date"].dt.month
    for col in INFODENGUE_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = 0.0

    agg = {
        "casos_est": "sum",
        "casos": "sum",
        "casprov": "sum",
        "p_inc100k": "sum",
        "Rt": "mean",
        "p_rt1": "mean",
        "nivel": "max",
        "nivel_inc": "max",
        "receptivo": "max",
        "transmissao": "max",
        "notif_accum_year": "max",
        "tempmin": "mean",
        "tempmed": "mean",
        "tempmax": "mean",
        "umidmin": "mean",
        "umidmed": "mean",
        "umidmax": "mean",
    }
    monthly = df.groupby(["iso_a0", "adm_1_name", "ano", "mes"], as_index=False).agg(agg)
    return monthly.rename(columns={col: f"infodengue_capital_{col}" for col in agg})
