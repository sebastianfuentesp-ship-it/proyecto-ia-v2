# -*- coding: utf-8 -*-
"""
Integracion de SINAN/OpenDataSUS para dengue Brasil.

Convierte los ZIP anuales DENGBRYY.csv.zip a una tabla mensual por estado:
iso_a0, adm_1_name, ano, mes, sinan_casos, source_date.
"""

import os
import urllib.request

import pandas as pd


UF_TO_STATE = {
    11: "RONDONIA",
    12: "ACRE",
    13: "AMAZONAS",
    14: "RORAIMA",
    15: "PARA",
    16: "AMAPA",
    17: "TOCANTINS",
    21: "MARANHAO",
    22: "PIAUI",
    23: "CEARA",
    24: "RIO GRANDE DO NORTE",
    25: "PARAIBA",
    26: "PERNAMBUCO",
    27: "ALAGOAS",
    28: "SERGIPE",
    29: "BAHIA",
    31: "MINAS GERAIS",
    32: "ESPIRITO SANTO",
    33: "RIO DE JANEIRO",
    35: "SAO PAULO",
    41: "PARANA",
    42: "SANTA CATARINA",
    43: "RIO GRANDE DO SUL",
    50: "MATO GROSSO DO SUL",
    51: "MATO GROSSO",
    52: "GOIAS",
    53: "DISTRITO FEDERAL",
}


def _year_zip_path(raw_dir, year):
    return os.path.join(raw_dir, f"DENGBR{str(year)[-2:]}.csv.zip")


def descargar_sinan_year(raw_dir, year):
    os.makedirs(raw_dir, exist_ok=True)
    path = _year_zip_path(raw_dir, year)
    if os.path.exists(path) and os.path.getsize(path) > 1024:
        return path
    yy = str(year)[-2:]
    url = f"https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SINAN/Dengue/csv/DENGBR{yy}.csv.zip"
    print(f"   [SINAN] Descargando {year}: {url}")
    urllib.request.urlretrieve(url, path)
    return path


def agregar_sinan_year(path, year, date_col="DT_SIN_PRI"):
    usecols = [date_col, "SG_UF", "CLASSI_FIN"]
    rows = []
    for chunk in pd.read_csv(
        path,
        compression="zip",
        usecols=usecols,
        encoding="latin1",
        chunksize=250_000,
        low_memory=False,
    ):
        chunk = chunk.rename(columns={date_col: "date"})
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk = chunk[chunk["date"].dt.year.eq(year)]
        chunk = chunk[chunk["SG_UF"].isin(UF_TO_STATE.keys())]
        # OpenDataSUS define casos probables como sospechosos notificados
        # excepto descartados. En SINAN dengue, CLASSI_FIN=5 es descartado.
        chunk = chunk[chunk["CLASSI_FIN"].fillna(-1).ne(5)]
        if chunk.empty:
            continue
        chunk["adm_1_name"] = chunk["SG_UF"].map(UF_TO_STATE)
        chunk["ano"] = chunk["date"].dt.year.astype(int)
        chunk["mes"] = chunk["date"].dt.month.astype(int)
        grouped = chunk.groupby(["adm_1_name", "ano", "mes"]).size().reset_index(name="sinan_casos")
        rows.append(grouped)
    if not rows:
        return pd.DataFrame(columns=["adm_1_name", "ano", "mes", "sinan_casos"])
    out = pd.concat(rows, ignore_index=True)
    return out.groupby(["adm_1_name", "ano", "mes"], as_index=False)["sinan_casos"].sum()


def cargar_sinan_brazil_mensual(raw_dir, start_year=2014, end_year=2022):
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(raw_dir, f"sinan_brazil_state_monthly_{start_year}_{end_year}.csv")
    if os.path.exists(out_path):
        return pd.read_csv(out_path)

    yearly = []
    for year in range(start_year, end_year + 1):
        zip_path = descargar_sinan_year(raw_dir, year)
        df_year = agregar_sinan_year(zip_path, year)
        df_year["source_date"] = "DT_SIN_PRI"
        yearly.append(df_year)
        print(f"   [SINAN] {year}: {int(df_year['sinan_casos'].sum())} casos")

    monthly = pd.concat(yearly, ignore_index=True)
    monthly.insert(0, "iso_a0", "BRA")
    monthly.to_csv(out_path, index=False)
    return monthly
