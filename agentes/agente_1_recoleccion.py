# -*- coding: utf-8 -*-
"""
SMA-ML/DL - Sistema Multi-Agente de Predicción de Dengue
Agente 1: Recolección
--------------------------------------------------
Responsabilidad: Ingesta automatizada, asíncrona y masiva del corpus histórico 2014-2024.
Realiza consultas a las APIs oficiales de NASA POWER y JMP (vía World Bank API),
utilizando caché local si los archivos crudos ya existen en el entorno.
"""

import os
import sys
import pandas as pd
import numpy as np
import requests
import time
import urllib.parse

if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import s3_client as s3
from infodengue_brazil import descargar_infodengue_capitales
from sinan_brazil import cargar_sinan_brazil_mensual

class AgenteRecoleccion:
    def __init__(self, base_dir=None):
        if base_dir is None:
            # Detectar directorio base del proyecto
            self.base_dir = r"c:\Users\yeshu\Documents\Inteligencia Artificial\Proyecto Final"
        else:
            self.base_dir = base_dir
            
        self.db_dir = os.path.join(self.base_dir, "Base de Datos")
        
        # Rutas de entrada
        self.dengue_path = os.path.join(self.db_dir, "datos_crudos", "Temporal_extract_V1_3.csv")
        self.paises_iso = ['ARG', 'BOL', 'BRA', 'COL', 'ECU', 'MEX', 'NIC', 'PAN', 'PER']
        
        # Nombres de países para geocodificación
        self.paises_nombres = {
            'ARG': 'Argentina', 'BOL': 'Bolivia', 'BRA': 'Brazil', 
            'COL': 'Colombia', 'ECU': 'Ecuador', 'MEX': 'Mexico', 
            'NIC': 'Nicaragua', 'PAN': 'Panama', 'PER': 'Peru'
        }
        
        # Coordenadas de contingencia (capitales o centros geográficos)
        self.fallback_coords = {
            'ARG': (-34.61, -58.38), 'BOL': (-17.78, -63.18), 'BRA': (-15.78, -47.93),
            'COL': (4.57, -74.30), 'ECU': (-2.17, -79.92), 'MEX': (23.63, -102.55),
            'NIC': (12.86, -85.20), 'PAN': (8.53, -80.78), 'PER': (-9.19, -75.01)
        }
        
        # Poblaciones crudas (Censos oficiales de cada país)
        self.pob_dir = os.path.join(self.db_dir, "datos_procesados", "poblacion")
        self.poblaciones_paths = {
            'ARG': os.path.join(self.pob_dir, "poblacion_argentina.csv"),
            'BOL': os.path.join(self.pob_dir, "poblacion_bolivia.csv"),
            'BRA': os.path.join(self.pob_dir, "poblacion_brazil.csv"),
            'COL': os.path.join(self.pob_dir, "poblacion_colombia.csv"),
            'ECU': os.path.join(self.pob_dir, "poblacion_ecuador.csv"),
            'MEX': os.path.join(self.pob_dir, "poblacion_mexico.csv"),
            'NIC': os.path.join(self.pob_dir, "poblacion_nicaragua.csv"),
            'PAN': os.path.join(self.pob_dir, "poblacion_panama.csv"),
            'PER': os.path.join(self.pob_dir, "poblacion_peru.csv")
        }
        
        # Rutas de salida para APIs y geocodificación
        self.clima_nasa_path = os.path.join(self.db_dir, "datos_crudos", "clima_nasa_crudo.csv")
        self.agua_jmp_path = os.path.join(self.db_dir, "datos_crudos", "agua_jmp_crudo.csv")
        self.enso_path = os.path.join(self.db_dir, "datos_crudos", "enso_oni_mensual.csv")
        self.nino12_path = os.path.join(self.db_dir, "datos_crudos", "nino12_noaa_mensual.csv")
        self.infodengue_brazil_path = os.path.join(self.db_dir, "datos_crudos", "infodengue_brazil_capitals_weekly.csv")
        self.sinan_brazil_dir = os.path.join(self.db_dir, "datos_crudos", "sinan_brazil")
        self.coords_cache_path = os.path.join(self.db_dir, "datos_crudos", "departamentos_coordenadas.csv")

    def geocodificar_departamento(self, iso, dept_name):
        """
        Obtiene latitud y longitud de un departamento usando Nominatim (OpenStreetMap).
        """
        pais_nombre = self.paises_nombres.get(iso, "")
        query = f"{dept_name}, {pais_nombre}"
        url = f"https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(query)}&format=json&limit=1"
        headers = {'User-Agent': 'DengueProjectPredictor/1.0 (yeshua.chavez@gmail.com)'}
        
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200:
                data = r.json()
                if data:
                    return float(data[0]['lat']), float(data[0]['lon'])
        except Exception as e:
            print(f"      [Advertencia] Error al geocodificar '{query}': {e}")
            
        return self.fallback_coords.get(iso, (0.0, 0.0))

    def resolver_coordenadas_departamentos(self, unique_depts):
        """
        Carga o calcula las coordenadas de todos los departamentos requeridos.
        """
        print("[Agente 1] Resolviendo coordenadas geográficas de departamentos...")
        if os.path.exists(self.coords_cache_path):
            print(f"   [Caché] Cargando caché de coordenadas desde '{self.coords_cache_path}'...")
            df_coords = pd.read_csv(self.coords_cache_path)
            unique_depts = pd.merge(unique_depts, df_coords, on=['iso_a0', 'adm_1_name'], how='left')
        else:
            unique_depts['lat'] = np.nan
            unique_depts['lon'] = np.nan

        # Geocodificar los que falten
        missing_coords = unique_depts[unique_depts['lat'].isnull()]
        if len(missing_coords) > 0:
            print(f"   [Geocodificación] Resolviendo {len(missing_coords)} departamentos...")
            for idx, row in missing_coords.iterrows():
                iso = row['iso_a0']
                dept = row['adm_1_name']
                print(f"      - Geocodificando {dept} ({iso})...", end=" ", flush=True)
                lat, lon = self.geocodificar_departamento(iso, dept)
                unique_depts.loc[
                    (unique_depts['iso_a0'] == iso) & (unique_depts['adm_1_name'] == dept), 
                    ['lat', 'lon']
                ] = [lat, lon]
                print(f"OK ({lat:.2f}, {lon:.2f})")
                time.sleep(1) # Respetar límites de Nominatim
                
            # Guardar la caché actualizada
            unique_depts[['iso_a0', 'adm_1_name', 'lat', 'lon']].to_csv(self.coords_cache_path, index=False)
            print(f"   [Caché] Coordenadas guardadas en '{self.coords_cache_path}'.")
            
        return unique_depts

    def recolectar_datos_climaticos(self, unique_depts):
        """
        Ingesta datos climáticos de NASA POWER.
        Si ya existe 'clima_nasa_crudo.csv', se carga localmente.
        Si no, ejecuta las consultas HTTP a la API de NASA POWER para todos los departamentos.
        """
        print("[Agente 1] Iniciando recolección de variables climáticas satelitales...")
        
        if os.path.exists(self.clima_nasa_path):
            print(f"INFO: [Agente 1] Archivo local '{self.clima_nasa_path}' detectado.")
            print("INFO: [Agente 1] Omitiendo consultas a la API de NASA POWER (Caché local activa).")
            df_clima = pd.read_csv(self.clima_nasa_path)
            return df_clima
            
        print("⚠️ ALERTA: [Agente 1] No se encontró clima_nasa_crudo.csv. Consultando API NASA POWER...")
        
        # Resolver coordenadas primero
        df_coords = self.resolver_coordenadas_departamentos(unique_depts)
        
        all_records = []
        total_depts = len(df_coords)
        
        for i, row in enumerate(df_coords.itertuples(), 1):
            iso = row.iso_a0
            dept = row.adm_1_name
            lat = row.lat
            lon = row.lon
            pais_nombre = self.paises_nombres.get(iso, "")
            
            print(f"   [{i:03d}/{total_depts}] NASA POWER para {dept} ({iso}) lat={lat:.2f}, lon={lon:.2f}...", end=" ", flush=True)
            
            url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
            params = {
                'parameters': 'T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M',
                'community': 'RE',
                'longitude': lon,
                'latitude': lat,
                'start': '2014',
                'end': '2022',
                'format': 'JSON'
            }
            
            success = False
            for attempt in range(3):
                try:
                    r = requests.get(url, params=params, timeout=60)
                    if r.status_code == 200:
                        data = r.json()
                        props = data["properties"]["parameter"]
                        
                        # Las claves de NASA POWER mensual son "201401", "201402", etc.
                        claves = list(props["T2M_MAX"].keys())
                        for clave in claves:
                            if clave.endswith("13"): # Promedio anual
                                continue
                            ano = int(clave[:4])
                            mes = int(clave[4:])
                            
                            all_records.append({
                                "iso_a0": iso,
                                "pais": pais_nombre,
                                "adm_1_name": dept,
                                "ano": ano,
                                "mes": mes,
                                "tmax_promedio": props["T2M_MAX"][clave],
                                "tmin_promedio": props["T2M_MIN"][clave],
                                "precipitacion": props["PRECTOTCORR"][clave],
                                "humedad_promedio": props["RH2M"][clave]
                            })
                        
                        print("OK")
                        success = True
                        break
                    else:
                        print(f"[Intento {attempt+1}] Error HTTP {r.status_code}...", end=" ", flush=True)
                except Exception as e:
                    print(f"[Intento {attempt+1}] Conexión fallida: {e}...", end=" ", flush=True)
                time.sleep(2)
                
            if not success:
                print("FALLÓ")
                # Fallback con datos nulos para no romper la ejecución
                print(f"      [Advertencia] Fallback de datos climáticos vacíos para {dept}.")
                
            time.sleep(0.5) # Pausa amigable con la API
            
        if len(all_records) == 0:
            raise RuntimeError("Error: No se pudo descargar ningún dato de clima de la API de NASA POWER.")
            
        df_clima = pd.DataFrame(all_records)
        df_clima.replace(-999.0, np.nan, inplace=True)
        # Rellenar nulos
        df_clima = df_clima.ffill().bfill()
        
        # Guardar en base de datos
        df_clima.to_csv(self.clima_nasa_path, index=False)
        print(f"SUCCESS: [Agente 1] Clima guardado en '{self.clima_nasa_path}' ({len(df_clima)} registros).")
        return df_clima

    def recolectar_datos_agua(self, unique_depts):
        """
        Ingesta datos de Agua potable desde JMP (vía API del Banco Mundial).
        Si ya existe 'agua_jmp_crudo.csv', lo lee localmente.
        Si no, realiza la consulta a la API de World Bank.
        """
        print("[Agente 1] Ingestando datos de agua básica (JMP)...")
        
        if os.path.exists(self.agua_jmp_path):
            print(f"INFO: [Agente 1] Archivo local '{self.agua_jmp_path}' detectado.")
            print("INFO: [Agente 1] Omitiendo consultas a la API de JMP (Caché local activa).")
            df_agua = pd.read_csv(self.agua_jmp_path)
            return df_agua
            
        print("⚠️ ALERTA: [Agente 1] No se encontró agua_jmp_crudo.csv. Consultando API de World Bank (JMP)...")
        
        wb_records = []
        for pais_iso in self.paises_iso:
            print(f"   [API JMP/WB] Consultando indicador SH.H2O.BASW.ZS para {pais_iso}...", end=" ", flush=True)
            url = f"https://api.worldbank.org/v2/country/{pais_iso}/indicator/SH.H2O.BASW.ZS?date=2014:2022&format=json&per_page=100"
            
            success = False
            for attempt in range(3):
                try:
                    r = requests.get(url, timeout=30)
                    if r.status_code == 200:
                        res = r.json()
                        if len(res) > 1 and res[1] is not None:
                            for entry in res[1]:
                                year = int(entry['date'])
                                val = entry['value']
                                wb_records.append({
                                    'iso_a0': pais_iso,
                                    'ano': year,
                                    'agua_basica': val if val is not None else np.nan
                                })
                            print("OK")
                            success = True
                            break
                        else:
                            print(f"[Intento {attempt+1}] Sin datos...", end=" ", flush=True)
                    else:
                        print(f"[Intento {attempt+1}] Error HTTP {r.status_code}...", end=" ", flush=True)
                except Exception as e:
                    print(f"[Intento {attempt+1}] Conexión fallida: {e}...", end=" ", flush=True)
                time.sleep(2)
                
            if not success:
                print("FALLÓ")
                # Crear datos ficticios o aproximados de contingencia para el país
                print(f"      [Advertencia] Fallback de datos de agua básica aproximados para {pais_iso}.")
                for year in range(2014, 2023):
                    wb_records.append({
                        'iso_a0': pais_iso,
                        'ano': year,
                        'agua_basica': 90.0 # Valor promedio razonable de acceso a agua
                    })
            time.sleep(0.5)

        df_wb = pd.DataFrame(wb_records)
        # Completar nulos mediante interpolación
        df_wb['agua_basica'] = df_wb.groupby('iso_a0')['agua_basica'].transform(
            lambda x: x.interpolate(method='linear', limit_direction='both').fillna(90.0)
        )
        
        # Mapear valores nacionales a cada departamento y cada mes
        print("   [Procesamiento] Mapeando agua nacional a nivel departamental y mensual...")
        mapped_records = []
        for row_dept in unique_depts.itertuples():
            iso = row_dept.iso_a0
            dept = row_dept.adm_1_name
            pais_nombre = self.paises_nombres.get(iso, "")
            
            # Filtro del país
            df_country_water = df_wb[df_wb['iso_a0'] == iso]
            
            for row_water in df_country_water.itertuples():
                ano = row_water.ano
                val = row_water.agua_basica
                
                # Generar para cada mes (1-12)
                for mes in range(1, 13):
                    mapped_records.append({
                        "iso_a0": iso,
                        "pais": pais_nombre,
                        "adm_1_name": dept,
                        "ano": ano,
                        "mes": mes,
                        "agua_basica": round(val, 4)
                    })
                    
        df_agua = pd.DataFrame(mapped_records)
        df_agua.to_csv(self.agua_jmp_path, index=False)
        print(f"SUCCESS: [Agente 1] Agua JMP guardada en '{self.agua_jmp_path}' ({len(df_agua)} registros).")
        return df_agua

    def recolectar_indice_enso(self):
        """
        Descarga y normaliza el Oceanic Nino Index (ONI) de NOAA CPC.

        Codificacion:
          enso_phase =  1  El Nino
          enso_phase = -1  La Nina
          enso_phase =  0  Neutral

        Esta variable exogena permite modelar eventos climaticos globales
        sin inferirlos desde los casos de dengue.
        """
        print("[Agente 1] Ingestando indice ENSO/ONI desde NOAA CPC...")

        if os.path.exists(self.enso_path):
            print(f"INFO: [Agente 1] Archivo local '{self.enso_path}' detectado.")
            print("INFO: [Agente 1] Omitiendo descarga ONI (cache local activa).")
            df_enso = pd.read_csv(self.enso_path)
            df_enso = self._fusionar_nino12_costero(df_enso)
            df_enso.to_csv(self.enso_path, index=False)
            return df_enso

        season_to_month = {
            "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4,
            "AMJ": 5, "MJJ": 6, "JJA": 7, "JAS": 8,
            "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
        }
        url = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            records = []
            for line in r.text.splitlines():
                parts = line.split()
                if len(parts) < 4 or parts[0] == "SEAS":
                    continue
                season, year_raw, _, anom_raw = parts[:4]
                if season not in season_to_month:
                    continue
                ano = int(year_raw)
                mes = season_to_month[season]
                oni = float(anom_raw)
                if 2014 <= ano <= 2022:
                    records.append({
                        "ano": ano,
                        "mes": mes,
                        "oni_index": round(oni, 3),
                        "enso_phase": 1 if oni >= 0.5 else (-1 if oni <= -0.5 else 0),
                        "el_nino_event": 1 if oni >= 0.5 else 0,
                        "la_nina_event": 1 if oni <= -0.5 else 0,
                    })
            df_enso = pd.DataFrame(records)
            if df_enso.empty:
                raise RuntimeError("NOAA no retorno registros ENSO para 2014-2022.")
        except Exception as e:
            print(f"   [Advertencia] No se pudo descargar ONI desde NOAA: {e}")
            print("   [Fallback] Usando calendario ENSO embebido 2014-2022.")
            df_enso = self._enso_fallback_2014_2022()

        os.makedirs(os.path.dirname(self.enso_path), exist_ok=True)
        df_enso = df_enso.sort_values(["ano", "mes"]).reset_index(drop=True)
        df_enso = self._fusionar_nino12_costero(df_enso)
        df_enso.to_csv(self.enso_path, index=False)
        print(f"SUCCESS: [Agente 1] ENSO/ONI guardado en '{self.enso_path}' ({len(df_enso)} registros).")
        return df_enso

    def recolectar_indice_nino12(self):
        """
        Descarga/cachea SST mensual Nino 1+2 desde NOAA PSL y calcula anomalias.

        Nino 1+2 esta frente a Peru/Ecuador y captura mejor la senal costera
        que ONI/Nino 3.4 para impactos peruanos. La anomalia se calcula contra
        climatologia mensual 1991-2020 para evitar usar informacion futura del
        periodo de prueba 2021-2022.
        """
        print("[Agente 1] Ingestando indice costero Nino 1+2 desde NOAA PSL...")
        if os.path.exists(self.nino12_path):
            print(f"INFO: [Agente 1] Archivo local '{self.nino12_path}' detectado.")
            return pd.read_csv(self.nino12_path)

        url = "https://psl.noaa.gov/data/correlation/nina1.data"
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            tokens = r.text.replace("\n", " ").split()
            records = []
            i = 2  # primeros tokens: anio inicial y final
            while i < len(tokens):
                ano = int(float(tokens[i]))
                vals = tokens[i + 1:i + 13]
                if len(vals) < 12:
                    break
                for mes, raw in enumerate(vals, 1):
                    val = float(raw)
                    if val > -90:
                        records.append({"ano": ano, "mes": mes, "nino12_sst": val})
                i += 13
            df_all = pd.DataFrame(records)
            clim = (
                df_all[df_all["ano"].between(1991, 2020)]
                .groupby("mes")["nino12_sst"]
                .mean()
                .rename("nino12_clim_1991_2020")
            )
            df_all = df_all.merge(clim, on="mes", how="left")
            df_all["nino12_anom"] = df_all["nino12_sst"] - df_all["nino12_clim_1991_2020"]
            df_n12 = df_all[df_all["ano"].between(2014, 2022)].copy()
            if df_n12.empty:
                raise RuntimeError("NOAA PSL no retorno Nino 1+2 para 2014-2022.")
            df_n12["nino12_sst"] = df_n12["nino12_sst"].round(3)
            df_n12["nino12_anom"] = df_n12["nino12_anom"].round(3)
            df_n12["coastal_el_nino_event"] = (df_n12["nino12_anom"] >= 0.5).astype(int)
            df_n12["coastal_la_nina_event"] = (df_n12["nino12_anom"] <= -0.5).astype(int)
            df_n12 = df_n12[
                ["ano", "mes", "nino12_sst", "nino12_anom",
                 "coastal_el_nino_event", "coastal_la_nina_event"]
            ].reset_index(drop=True)
        except Exception as e:
            print(f"   [Advertencia] No se pudo descargar Nino 1+2 desde NOAA PSL: {e}")
            print("   [Fallback] Usando Nino 1+2 neutro para preservar el pipeline.")
            df_n12 = pd.DataFrame([
                {
                    "ano": ano,
                    "mes": mes,
                    "nino12_sst": 0.0,
                    "nino12_anom": 0.0,
                    "coastal_el_nino_event": 0,
                    "coastal_la_nina_event": 0,
                }
                for ano in range(2014, 2023)
                for mes in range(1, 13)
            ])

        os.makedirs(os.path.dirname(self.nino12_path), exist_ok=True)
        df_n12.to_csv(self.nino12_path, index=False)
        print(f"SUCCESS: [Agente 1] Nino 1+2 guardado en '{self.nino12_path}' ({len(df_n12)} registros).")
        return df_n12

    def _fusionar_nino12_costero(self, df_enso):
        df_enso = df_enso.copy()
        for col in ["nino12_sst", "nino12_anom", "coastal_el_nino_event", "coastal_la_nina_event"]:
            if col in df_enso.columns:
                df_enso.drop(columns=[col], inplace=True)
        df_n12 = self.recolectar_indice_nino12()
        df_enso = pd.merge(df_enso, df_n12, on=["ano", "mes"], how="left")
        for col in ["nino12_sst", "nino12_anom"]:
            df_enso[col] = df_enso[col].fillna(0.0)
        for col in ["coastal_el_nino_event", "coastal_la_nina_event"]:
            df_enso[col] = df_enso[col].fillna(0).astype(int)
        return df_enso

    def _enso_fallback_2014_2022(self):
        records = []
        phase_by_year_month = {
            2014: {**{m: 0 for m in range(1, 10)}, **{m: 1 for m in range(10, 13)}},
            2015: {m: 1 for m in range(1, 13)},
            2016: {**{m: 1 for m in range(1, 6)}, **{m: 0 for m in range(6, 8)}, **{m: -1 for m in range(8, 13)}},
            2017: {1: -1, **{m: 0 for m in range(2, 10)}, **{m: -1 for m in range(10, 13)}},
            2018: {**{m: -1 for m in range(1, 4)}, **{m: 0 for m in range(4, 10)}, **{m: 1 for m in range(10, 13)}},
            2019: {**{m: 1 for m in range(1, 7)}, **{m: 0 for m in range(7, 13)}},
            2020: {**{m: 0 for m in range(1, 8)}, **{m: -1 for m in range(8, 13)}},
            2021: {**{m: -1 for m in range(1, 6)}, **{m: 0 for m in range(6, 8)}, **{m: -1 for m in range(8, 13)}},
            2022: {m: -1 for m in range(1, 13)},
        }
        for ano in range(2014, 2023):
            for mes in range(1, 13):
                phase = phase_by_year_month[ano][mes]
                oni = 0.7 if phase == 1 else (-0.7 if phase == -1 else 0.0)
                records.append({
                    "ano": ano,
                    "mes": mes,
                    "oni_index": oni,
                    "enso_phase": phase,
                    "el_nino_event": 1 if phase == 1 else 0,
                    "la_nina_event": 1 if phase == -1 else 0,
                })
        return pd.DataFrame(records)

    def recolectar_casos_dengue(self):
        """
        Carga y filtra los casos de dengue de OpenDengue.
        """
        print("[Agente 1] Cargando series epidemiológicas de casos de dengue (OpenDengue)...")
        if not os.path.exists(self.dengue_path):
            raise FileNotFoundError(f"Error crítico: No se encontró el archivo de casos crudos '{self.dengue_path}'")
            
        # Columnas a leer para optimizar memoria
        cols_to_use = ['ISO_A0', 'adm_1_name', 'Year', 'dengue_total', 'calendar_start_date', 'T_res']
        
        # Cargar en dataframe
        df = pd.read_csv(self.dengue_path, usecols=cols_to_use)
        print(f"   [OpenDengue] Casos crudos cargados. Dimensiones: {df.shape}")
        
        # Filtrar por los 9 países, nivel departamental (o superior) y años 2014-2024
        df_filtered = df[
            (df['ISO_A0'].isin(self.paises_iso)) &
            (df['Year'] >= 2014) &
            (df['Year'] <= 2022)
        ].copy()
        
        # Estandarizar nombre nulos o vacíos
        df_filtered['adm_1_name'] = df_filtered['adm_1_name'].fillna('UNKNOWN')
        
        print(f"   [OpenDengue] Casos filtrados (2014-2024, 9 países). Dimensiones: {df_filtered.shape}")
        return df_filtered

    def recolectar_poblaciones(self):
        """
        Ingesta los datos de población subnacional de los Censos Gubernamentales locales (los 9 archivos CSV).
        """
        print("[Agente 1] Ingestando datos de población subnacional (Censos Gubernamentales)...")
        poblacion_dfs = []
        
        for pais, path in self.poblaciones_paths.items():
            if not os.path.exists(path):
                raise FileNotFoundError(f"Error crítico: Falta archivo de población para {pais}: {path}")
                
            df_pop = pd.read_csv(path)
            
            # Estandarizar columna de año (handle anio / ano)
            if 'anio' in df_pop.columns:
                df_pop.rename(columns={'anio': 'ano'}, inplace=True)
                
            print(f"   [Censo {pais}] Cargado. Departamentos: {df_pop['adm_1_name'].nunique()} | Años: {sorted(df_pop['ano'].unique())}")
            df_pop['iso_a0'] = pais
            poblacion_dfs.append(df_pop)
            
        df_poblaciones_all = pd.concat(poblacion_dfs, ignore_index=True)
        print(f"   [Censos] Total poblaciones ingestadas: {df_poblaciones_all.shape[0]} registros.")
        return df_poblaciones_all

    def recolectar_infodengue_brasil(self):
        """
        Descarga/cachea InfoDengue Brasil para capitales estatales.
        Agente 2 lo usa solo como variables rezagadas para evitar leakage.
        """
        print("[Agente 1] Ingestando InfoDengue Brasil (capitales estatales)...")
        df_info = descargar_infodengue_capitales(self.infodengue_brazil_path)
        print(f"   -> InfoDengue Brasil ingestada con exito: {df_info.shape}")
        return df_info

    def recolectar_sinan_brasil(self):
        """
        Descarga/cachea SINAN/OpenDataSUS Brasil agregado por estado y mes.
        Se usa como objetivo oficial para Brasil, no como predictor del mismo mes.
        """
        print("[Agente 1] Ingestando SINAN/OpenDataSUS Brasil...")
        df_sinan = cargar_sinan_brazil_mensual(self.sinan_brazil_dir, 2014, 2022)
        print(f"   -> SINAN Brasil mensual ingestada con exito: {df_sinan.shape}")
        return df_sinan

    def ejecutar_ingesta(self):
        """
        Ejecuta el flujo secuencial de ingesta de datos.
        """
        print("="*70)
        print("  EJECUTANDO INGESTA DE DATOS — AGENTE 1: RECOLECCIÓN")
        print("="*70)
        
        # 1. Cargar poblaciones para saber qué departamentos y años existen
        df_poblaciones = self.recolectar_poblaciones()
        
        # 2. Extraer combinaciones únicas de departamentos para API
        unique_depts = df_poblaciones[['iso_a0', 'adm_1_name']].drop_duplicates().reset_index(drop=True)
        print(f"   [Estructura] Total departamentos únicos en Censos: {len(unique_depts)}")
        
        # 3. Clima NASA
        df_clima = self.recolectar_datos_climaticos(unique_depts)
        print(f"   -> Clima ingestando con éxito: {df_clima.shape}")
        
        # 4. Agua JMP
        df_agua = self.recolectar_datos_agua(unique_depts)
        print(f"   -> Agua JMP ingestada con éxito: {df_agua.shape}")

        # 5. ENSO/ONI global
        df_enso = self.recolectar_indice_enso()
        print(f"   -> ENSO/ONI ingestando con éxito: {df_enso.shape}")
        
        # 6. Casos Dengue
        df_casos = self.recolectar_casos_dengue()
        print(f"   -> Casos de dengue ingestados con éxito: {df_casos.shape}")
        
        # 7. InfoDengue Brasil
        df_infodengue = self.recolectar_infodengue_brasil()

        # 8. SINAN/OpenDataSUS Brasil
        df_sinan_brazil = self.recolectar_sinan_brasil()

        # Subir archivos crudos actualizados a S3
        print("[Agente 1] Subiendo datos crudos a S3...")
        crudos_dir = self.raw_dir if hasattr(self, 'raw_dir') else os.path.join(self.db_dir, "datos_crudos")
        for fname in ["clima_nasa_crudo.csv", "agua_jmp_crudo.csv", "enso_oni_mensual.csv",
                      "nino12_noaa_mensual.csv",
                      "infodengue_brazil_capitals_weekly.csv",
                      "Temporal_extract_V1_3.csv", "departamentos_coordenadas.csv"]:
            local = os.path.join(crudos_dir, fname)
            if os.path.exists(local):
                s3.upload(local, s3.PREFIX_CRUDOS + fname)

        print("SUCCESS: [Agente 1] Ingesta y recolección completada para todos los dominios.")
        print("="*70)

        return {
            'clima': df_clima,
            'agua': df_agua,
            'enso': df_enso,
            'infodengue': df_infodengue,
            'sinan_brazil': df_sinan_brazil,
            'casos': df_casos,
            'poblacion': df_poblaciones
        }

if __name__ == "__main__":
    agente = AgenteRecoleccion()
    datos = agente.ejecutar_ingesta()
