# -*- coding: utf-8 -*-
"""
SMA-ML/DL - Sistema Multi-Agente de Predicción de Dengue
Agente 5: Orquestador de Consenso (Ensemble + Alertas)
--------------------------------------------------
Responsabilidad: Unifica las predicciones del Agente 3 (XGBoost) y el Agente 4
(LSTM PyTorch) mediante promedio de ensemble, clasifica el nivel de riesgo
epidemiológico con percentiles históricos calibrados por departamento, y coordina
la respuesta final del sistema multi-agente.
"""

import os
import numpy as np
import pandas as pd


class AgenteOrquestador:
    """
    Agente 5 — Orquestador del Sistema Multi-Agente SMA-ML/DL.

    Flujo de inferencia:
      Agente 3 (XGBoost)  ─┐
                             ├─► Ensemble (promedio) ─► Nivel de Riesgo
      Agente 4 (LSTM)     ─┘

    Niveles de alerta calibrados con percentiles históricos:
      Normal     (<p25)
      Vigilancia (p25–p50)
      Alerta     (p50–p90)
      Epidemia   (>p90)
    """

    _NIVELES = {
        "normal":     {"nivel": "Normal",     "codigo": "normal",     "color": "#10b981"},
        "vigilancia": {"nivel": "Vigilancia", "codigo": "vigilancia", "color": "#eab308"},
        "alerta":     {"nivel": "Alerta",     "codigo": "alerta",     "color": "#f97316"},
        "epidemia":   {"nivel": "Epidemia",   "codigo": "epidemia",   "color": "#ef4444"},
    }

    def __init__(self, agente_ml, agente_dl, df_master, df_coords=None, metrics=None):
        """
        Args:
            agente_ml:  AgentePrediccionML cargado en modo inferencia (cargar_modelo).
            agente_dl:  AgentePrediccionDL cargado en modo inferencia (cargar_modelo).
            df_master:  DataFrame maestro mensual (dataset_maestro_mensual_latam.csv).
            df_coords:  DataFrame de coordenadas departamentales (opcional).
            metrics:    Dict con métricas de entrenamiento, incluye ensemble_w_xgb/lstm (opcional).
        """
        self.agente_ml = agente_ml
        self.agente_dl = agente_dl
        self.df_master = df_master
        self.df_coords = df_coords

        # Pesos del ensemble: cargados desde metrics.json si están disponibles
        self._w_xgb  = float((metrics or {}).get("ensemble_w_xgb",  0.5))
        self._w_lstm = float((metrics or {}).get("ensemble_w_lstm", 0.5))
        self._ensemble_weights = (metrics or {}).get("ensemble_weights")
        self._peak_correction = (metrics or {}).get("peak_correction", {})
        self._residual_correction = (metrics or {}).get("residual_peak_correction", {})
        self._peru_residual_correction = (metrics or {}).get("peru_residual_peak_correction", {})

        # Percentiles globales como fallback cuando el departamento no tiene historial suficiente
        self.p25 = float(df_master["incidencia_dengue"].quantile(0.25))
        self.p50 = float(df_master["incidencia_dengue"].quantile(0.50))
        self.p90 = float(df_master["incidencia_dengue"].quantile(0.90))

        # Mapa de vecinos espaciales: (iso_a0, adm_upper) → [3 adm_upper más cercanos]
        self._neighbor_map = {}
        if df_coords is not None:
            df_c = df_coords.copy()
            df_c['iso_a0']     = df_c['iso_a0'].astype(str).str.strip().str.upper()
            df_c['adm_1_name'] = df_c['adm_1_name'].astype(str).str.strip().str.upper()
            for country in df_c['iso_a0'].unique():
                cc = df_c[df_c['iso_a0'] == country]
                depts  = cc['adm_1_name'].values
                coords = cc[['lat', 'lon']].values
                for i, d_i in enumerate(depts):
                    dists = sorted(
                        [(depts[j], np.sqrt((coords[i, 0] - coords[j, 0])**2 +
                                            (coords[i, 1] - coords[j, 1])**2))
                         for j in range(len(depts)) if j != i],
                        key=lambda x: x[1]
                    )
                    self._neighbor_map[(country, d_i)] = [d[0] for d in dists[:3]]

        # Tabla de lookup: (iso_a0, adm_upper, ano, mes) → incidencia_dengue
        df_lu = df_master.copy()
        df_lu['iso_u'] = df_lu['iso_a0'].astype(str).str.strip().str.upper()
        df_lu['adm_u'] = df_lu['adm_1_name'].astype(str).str.strip().str.upper()
        self._inc_lookup = {
            (r.iso_u, r.adm_u, int(r.ano), int(r.mes)): float(r.incidencia_dengue)
            for r in df_lu.itertuples()
        }

        print(f"   [Agente 5] Orquestador listo — percentiles globales: "
              f"p25={self.p25:.2f}, p50={self.p50:.2f}, p90={self.p90:.2f}")
        print(f"   [Agente 5] Vecinos espaciales pre-computados para "
              f"{len(self._neighbor_map)} departamentos.")

    # ─────────────────────────────────────────────────────────────
    # CLASIFICACIÓN DE RIESGO EPIDEMIOLÓGICO
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _subregion_peru(adm_1_name):
        dept = str(adm_1_name or "").strip().upper()
        if dept in {'LORETO', 'UCAYALI', 'MADRE DE DIOS', 'AMAZONAS', 'SAN MARTIN'}:
            return 'amazonia'
        if dept in {'TUMBES', 'PIURA', 'LAMBAYEQUE'}:
            return 'costa_norte'
        if dept == 'ICA':
            return 'costa_centro_sur'
        return 'otros'

    def calcular_nivel_riesgo(self, pred_val, iso_a0=None, adm_1_name=None):
        """Clasifica el nivel de riesgo usando percentiles del departamento (o globales)."""
        p25, p50, p90 = self.p25, self.p50, self.p90

        if iso_a0 and adm_1_name:
            df_dept = self.df_master[
                (self.df_master['iso_a0'] == iso_a0.strip().upper()) &
                (self.df_master['adm_1_name'].str.upper() == adm_1_name.strip().upper())
            ]
            if not df_dept.empty:
                p25 = float(df_dept["incidencia_dengue"].quantile(0.25))
                p50 = max(float(df_dept["incidencia_dengue"].quantile(0.50)), 0.5)
                p90 = max(float(df_dept["incidencia_dengue"].quantile(0.90)), 5.0)

        if pred_val <= p25:
            return self._NIVELES["normal"]
        elif pred_val <= p50:
            return self._NIVELES["vigilancia"]
        elif pred_val <= p90:
            return self._NIVELES["alerta"]
        else:
            return self._NIVELES["epidemia"]

    def _valor_feature(self, feat, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u):
        """Reconstruye en inferencia las mismas features creadas por Agente 2."""
        def _row_get(row, key, default=0.0):
            if isinstance(row, dict):
                return row.get(key, default)
            if hasattr(row, "get"):
                return row.get(key, default)
            return getattr(row, key, default)

        def _dias_mes(row):
            ano = int(_row_get(row, "ano", base_record.get("ano", 2022)))
            mes = int(_row_get(row, "mes", ref_mes))
            return float(pd.Period(f"{ano}-{mes:02d}", freq="M").days_in_month)

        def _derived(row, name):
            tmax = float(_row_get(row, "tmax_promedio", 0.0))
            tmin = float(_row_get(row, "tmin_promedio", 0.0))
            precip = float(_row_get(row, "precipitacion", 0.0))
            humedad = float(_row_get(row, "humedad_promedio", 0.0))
            tmean = (tmax + tmin) / 2.0
            dias = _dias_mes(row)
            precip_mensual = precip * dias
            temp_suitability = float(np.exp(-((tmean - 28.0) ** 2) / (2 * 6.0 ** 2)))
            values = {
                "dias_mes": dias,
                "tmean_promedio": tmean,
                "amplitud_termica": tmax - tmin,
                "precipitacion_mensual": precip_mensual,
                "temp_suitability": temp_suitability,
                "precip_x_humedad": precip_mensual * humedad,
            }
            return float(values.get(name, _row_get(row, name, 0.0)))

        derived_features = {
            "dias_mes", "tmean_promedio", "amplitud_termica",
            "precipitacion_mensual", "temp_suitability", "precip_x_humedad",
        }
        if feat in derived_features:
            return _derived(base_record, feat)

        if feat == "mes_sin":
            return float(np.sin(2 * np.pi * ref_mes / 12))
        if feat == "mes_cos":
            return float(np.cos(2 * np.pi * ref_mes / 12))
        if feat == "incidencia_roll3":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 3):ref_idx].values
            return float(np.mean(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_roll6":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 6):ref_idx].values
            return float(np.mean(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_roll3_std":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 3):ref_idx].values
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if feat == "incidencia_roll6_std":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 6):ref_idx].values
            return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if feat == "incidencia_roll3_max":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 3):ref_idx].values
            return float(np.max(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_roll6_max":
            vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 6):ref_idx].values
            return float(np.max(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_expanding_mean":
            vals = df_dept['incidencia_dengue'].iloc[:ref_idx].values
            return float(np.mean(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_expanding_max":
            vals = df_dept['incidencia_dengue'].iloc[:ref_idx].values
            return float(np.max(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_same_month_mean":
            vals = df_dept[
                (df_dept.index < ref_idx) & (df_dept['mes'] == ref_mes)
            ]['incidencia_dengue'].values
            return float(np.mean(vals)) if len(vals) > 0 else 0.0
        if feat == "incidencia_diff1":
            return self._valor_feature("incidencia_lag1", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) - self._valor_feature("incidencia_lag2", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
        if feat == "incidencia_diff3":
            return self._valor_feature("incidencia_lag1", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) - self._valor_feature("incidencia_lag3", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
        if feat == "incidencia_accel1":
            lag1 = self._valor_feature("incidencia_lag1", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
            lag2 = self._valor_feature("incidencia_lag2", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
            lag3 = self._valor_feature("incidencia_lag3", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
            return (lag1 - lag2) - (lag2 - lag3)
        if feat == "incidencia_growth1":
            return self._valor_feature("incidencia_lag1", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) / (self._valor_feature("incidencia_lag2", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) + 1.0)
        if feat == "incidencia_growth_roll3":
            return self._valor_feature("incidencia_lag1", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) / (self._valor_feature("incidencia_roll3", df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u) + 1.0)

        climate_roll_sources = {
            "tmean": "tmean_promedio",
            "precipitacion_mensual": "precipitacion_mensual",
            "humedad": "humedad_promedio",
            "temp_suitability": "temp_suitability",
        }
        for short, col in climate_roll_sources.items():
            for window in (3, 6):
                if feat == f"{short}_roll{window}":
                    rows = df_dept.iloc[max(0, ref_idx - window):ref_idx]
                    vals = [
                        _derived(r.to_dict(), col) if col in derived_features else float(r.get(col, 0.0))
                        for _, r in rows.iterrows()
                    ]
                    return float(np.mean(vals)) if vals else 0.0

        climate_anom = {
            "tmax": "tmax_promedio",
            "tmin": "tmin_promedio",
            "precipitacion": "precipitacion",
            "humedad": "humedad_promedio",
            "tmean": "tmean_promedio",
            "precipitacion_mensual": "precipitacion_mensual",
            "temp_suitability": "temp_suitability",
        }
        for short, col in climate_anom.items():
            mean_name = f"{short}_same_month_mean"
            anom_name = f"{short}_anom_same_month"
            ratio_name = f"{short}_ratio_same_month"
            if feat in {mean_name, anom_name, ratio_name}:
                hist_rows = df_dept[
                    (df_dept.index < ref_idx) & (df_dept['mes'] == ref_mes)
                ]
                if col in derived_features:
                    hist = [_derived(r.to_dict(), col) for _, r in hist_rows.iterrows()]
                    current = _derived(base_record, col)
                else:
                    hist = hist_rows[col].values
                    current = float(base_record.get(col, 0.0))
                hist_mean = float(np.mean(hist)) if len(hist) > 0 else current
                if feat == mean_name:
                    return hist_mean
                if feat == anom_name:
                    return current - hist_mean
                return current / (abs(hist_mean) + 1.0)

        if feat.startswith("pais_"):
            return 1.0 if feat[len("pais_"):].upper() == iso_a0 else 0.0
        if feat.startswith("oni_x_pais_"):
            pais_feat = feat[len("oni_x_pais_"):].upper()
            return float(base_record.get("oni_index", 0.0)) if pais_feat == iso_a0 else 0.0
        if feat.startswith("dept_"):
            dept_key = f"{iso_a0}_{adm_1_name_u}"
            return 1.0 if feat[len("dept_"):].upper() == dept_key else 0.0
        if feat == "peru_norte_costa":
            peru_norte_costa = {
                "TUMBES", "PIURA", "LAMBAYEQUE", "LA LIBERTAD",
                "ANCASH", "LIMA", "CALLAO", "ICA"
            }
            return 1.0 if iso_a0 == "PER" and adm_1_name_u in peru_norte_costa else 0.0
        if feat == "peru_amazonia":
            peru_amazonia = {"LORETO", "UCAYALI", "MADRE DE DIOS", "AMAZONAS", "SAN MARTIN"}
            return 1.0 if iso_a0 == "PER" and adm_1_name_u in peru_amazonia else 0.0

        if "_x_" in feat:
            left, right = feat.split("_x_", 1)
            return (
                self._valor_feature(left, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
                * self._valor_feature(right, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
            )

        aliases = {
            "oni": "oni_index",
            "tmax": "tmax_promedio",
            "tmin": "tmin_promedio",
            "humedad": "humedad_promedio",
            "precipitacion": "precipitacion",
            "incidencia": "incidencia_dengue",
        }
        direct_col = aliases.get(feat, feat)
        val = base_record.get(direct_col)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            return float(val)

        if "_lag" in feat:
            parts = feat.split("_lag")
            var_base = parts[0]
            try:
                lag_num = int(parts[1])
            except ValueError:
                return 0.0

            lag_val = None
            if ref_idx >= lag_num:
                if var_base == "incidencia_vecinos":
                    lag_row = df_dept.iloc[ref_idx - lag_num]
                    lag_ano = int(lag_row['ano'])
                    lag_mes = int(lag_row['mes'])
                    nbrs = self._neighbor_map.get((iso_a0, adm_1_name_u), [])
                    vals = [self._inc_lookup.get((iso_a0, n, lag_ano, lag_mes)) for n in nbrs]
                    vals = [v for v in vals if v is not None and not np.isnan(v)]
                    lag_val = float(np.mean(vals)) if vals else self._inc_lookup.get((iso_a0, adm_1_name_u, lag_ano, lag_mes))
                else:
                    derived_lag_aliases = {
                        "tmean": "tmean_promedio",
                        "amplitud": "amplitud_termica",
                        "precipitacion_mensual": "precipitacion_mensual",
                        "temp_suitability": "temp_suitability",
                    }
                    col_real = derived_lag_aliases.get(var_base, aliases.get(var_base, var_base))
                    if col_real in derived_features:
                        lag_val = _derived(df_dept.loc[ref_idx - lag_num].to_dict(), col_real)
                    elif col_real in df_dept.columns:
                        lag_val = df_dept.loc[ref_idx - lag_num, col_real]

            if lag_val is None or (isinstance(lag_val, float) and np.isnan(lag_val)):
                med = df_dept[df_dept['mes'] == ref_mes].median(numeric_only=True).to_dict()
                lag_val = med.get(aliases.get(var_base, var_base), 0.0)
            return float(lag_val)

        return 0.0

    def _construir_vector_features(self, cols_feat, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u):
        return [
            self._valor_feature(feat, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u)
            for feat in cols_feat
        ]

    # ─────────────────────────────────────────────────────────────
    # PREDICCIÓN ORQUESTADA (AGENTE 3 + AGENTE 4 + ENSEMBLE)
    # ─────────────────────────────────────────────────────────────

    def predecir_departamento(self, iso_a0, adm_1_name, ano=None, mes=None, clima_overrides=None, compute_shap=False):
        """
        Orquesta la predicción completa de incidencia de dengue para un departamento.

        Pasos:
          1. Recupera el historial del departamento.
          2. Construye el vector de features para Agente 3 (XGBoost).
          3. Agente 3 → predicción ML + SHAP local.
          4. Agente 4 → predicción LSTM con secuencia de 12 meses.
          5. Ensemble = (ML + LSTM) / 2.
          6. Clasifica nivel de riesgo para cada predicción.

        Returns:
            dict con prediccion_ml, prediccion_lstm, prediccion_ensemble,
            riesgo_*, shap_local, features_usadas, percentiles_locales.
        """
        iso_a0 = iso_a0.strip().upper()
        adm_1_name_u = adm_1_name.strip().upper()

        df_dept = self.df_master[
            (self.df_master['iso_a0'] == iso_a0) &
            (self.df_master['adm_1_name'].str.upper() == adm_1_name_u)
        ].sort_values(['ano', 'mes']).reset_index(drop=True)

        if df_dept.empty:
            raise ValueError(f"No se encontraron registros para {adm_1_name} ({iso_a0})")

        # ── Registro de referencia ──
        target_row = pd.DataFrame()
        if ano is not None and mes is not None:
            target_row = df_dept[(df_dept['ano'] == ano) & (df_dept['mes'] == mes)]
        if target_row.empty:
            target_row = df_dept.iloc[[-1]]

        base_record = target_row.iloc[0].to_dict()
        ref_idx = list(target_row.index)[0]
        ref_mes = int(base_record.get('mes', 1))

        # Si el usuario especificó un mes objetivo, usarlo para mes_sin/mes_cos
        # aunque no exista ese mes en el CSV (ej: predecir julio 2026)
        if mes is not None:
            ref_mes = int(mes)

        if clima_overrides:
            for key, val in clima_overrides.items():
                if key in base_record:
                    base_record[key] = float(val)

        # ── Vector de features para Agente 3 ──
        cols_feat = self.agente_ml.cols_feat
        # Estas features se recalculan siempre; no deben venir del CSV ni de clima_overrides
        _ALWAYS_COMPUTED = {"mes_sin", "mes_cos", "incidencia_roll3", "incidencia_roll6"}
        vector = []
        for feat in cols_feat:
            val = None if feat in _ALWAYS_COMPUTED else base_record.get(feat)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                vector.append(val)
            elif feat.startswith("incidencia_expanding") or feat in {"incidencia_same_month_mean", "incidencia_roll3_std", "incidencia_roll6_std", "incidencia_roll3_max", "incidencia_roll6_max", "incidencia_diff1", "incidencia_diff3", "incidencia_accel1", "incidencia_growth1", "incidencia_growth_roll3", "dias_mes", "tmean_promedio", "amplitud_termica", "precipitacion_mensual", "temp_suitability", "precip_x_humedad", "tmean_roll3", "tmean_roll6", "precipitacion_mensual_roll3", "precipitacion_mensual_roll6", "humedad_roll3", "humedad_roll6", "temp_suitability_roll3", "temp_suitability_roll6"} or feat.startswith(("tmean_lag", "amplitud_lag", "precipitacion_mensual_lag", "temp_suitability_lag")) or feat.endswith("_same_month_mean") or feat.endswith("_anom_same_month") or feat.endswith("_ratio_same_month") or feat.startswith("oni_lag") or feat.startswith("pais_") or feat.startswith("dept_") or feat.startswith("oni_x_") or "_x_" in feat:
                vector.append(self._valor_feature(feat, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u))
            elif "_lag" in feat:
                parts = feat.split("_lag")
                var_base = parts[0]
                lag_num = int(parts[1])
                lag_val = None
                if ref_idx >= lag_num:
                    if var_base == "incidencia_vecinos":
                        lag_row  = df_dept.iloc[ref_idx - lag_num]
                        lag_ano  = int(lag_row['ano'])
                        lag_mes  = int(lag_row['mes'])
                        nbrs = self._neighbor_map.get((iso_a0, adm_1_name_u), [])
                        vals = [self._inc_lookup.get((iso_a0, n, lag_ano, lag_mes))
                                for n in nbrs]
                        vals = [v for v in vals if v is not None and not np.isnan(v)]
                        if vals:
                            lag_val = float(np.mean(vals))
                        else:
                            # Fallback: propia incidencia (idéntico a Agente 2)
                            lag_val = self._inc_lookup.get(
                                (iso_a0, adm_1_name_u, lag_ano, lag_mes))
                    else:
                        map_vars = {
                            "tmax": "tmax_promedio", "tmin": "tmin_promedio",
                            "precipitacion": "precipitacion", "humedad": "humedad_promedio",
                            "incidencia": "incidencia_dengue",
                        }
                        col_real = map_vars.get(var_base, var_base)
                        if col_real in df_dept.columns:
                            lag_val = df_dept.loc[ref_idx - lag_num, col_real]
                if lag_val is None or (isinstance(lag_val, float) and np.isnan(lag_val)):
                    med = df_dept[df_dept['mes'] == ref_mes].median(numeric_only=True).to_dict()
                    lag_val = med.get(var_base, 0.0)
                vector.append(lag_val)
            elif feat == "incidencia_roll3":
                vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 3):ref_idx].values
                vector.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            elif feat == "incidencia_roll6":
                vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 6):ref_idx].values
                vector.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            elif feat == "mes_sin":
                vector.append(float(np.sin(2 * np.pi * ref_mes / 12)))
            elif feat == "mes_cos":
                vector.append(float(np.cos(2 * np.pi * ref_mes / 12)))
            else:
                vector.append(0.0)

        if clima_overrides:
            for i, feat in enumerate(cols_feat):
                if feat in clima_overrides and feat not in _ALWAYS_COMPUTED:
                    vector[i] = float(clima_overrides[feat])

        # ── Agente 3: XGBoost ──
        res_ml = self.agente_ml.predecir(
            vector,
            compute_shap=compute_shap,
            iso_a0=iso_a0,
            adm_1_name=adm_1_name,
        )
        pred_ml = res_ml["prediccion_ml"]

        # ── Agente 4: LSTM PyTorch ──
        pred_lstm = self.agente_dl.predecir_secuencia(df_dept, ref_idx, clima_overrides)
        pred_country_xgb = res_ml.get("prediccion_country_xgb")
        pred_rf = res_ml.get("prediccion_rf")
        pred_hgb = res_ml.get("prediccion_hgb")
        pred_hgb_log_peak = res_ml.get("prediccion_hgb_log_peak")
        pred_hgb_sqrt_peak = res_ml.get("prediccion_hgb_sqrt_peak")
        residual_peak = res_ml.get("correccion_residual_peak")
        residual_peru = res_ml.get("correccion_residual_peru")

        # ── Agente 5: Ensemble con pesos óptimos ──
        if isinstance(self._ensemble_weights, dict):
            preds = {
                "xgb": pred_ml,
                "country_xgb": pred_country_xgb,
                "rf": pred_rf,
                "hgb": pred_hgb,
                "hgb_log_peak": pred_hgb_log_peak,
                "hgb_sqrt_peak": pred_hgb_sqrt_peak,
                "lstm": pred_lstm,
            }
            available = [
                (float(w), float(preds[k]))
                for k, w in self._ensemble_weights.items()
                if k in preds and preds[k] is not None
            ]
            total_w = sum(w for w, _ in available)
            pred_ens = (
                float(sum(w * p for w, p in available) / total_w)
                if total_w > 0 else pred_ml
            )
        elif pred_lstm is not None:
            pred_ens = self._w_xgb * pred_ml + self._w_lstm * pred_lstm
        else:
            pred_ens = pred_ml

        if isinstance(self._peak_correction, dict) and self._peak_correction.get("enabled"):
            countries = {str(c).strip().upper() for c in self._peak_correction.get("countries", [])}
            threshold = float(self._peak_correction.get("threshold_pred", np.inf))
            factor = float(self._peak_correction.get("factor", 1.0))
            if iso_a0 in countries and pred_hgb is not None and float(pred_hgb) >= threshold:
                pred_ens = pred_ens * factor

        if (
            isinstance(self._residual_correction, dict) and
            self._residual_correction.get("enabled") and
            residual_peak is not None
        ):
            countries = {
                str(c).strip().upper()
                for c in self._residual_correction.get("countries", [])
            }
            months_by_country = self._residual_correction.get("seasonal_months_by_country", {})
            thresholds = self._residual_correction.get("threshold_pred_by_country", {})
            clip = float(self._residual_correction.get("clip", 0.0))
            alpha = float(self._residual_correction.get("alpha", 0.0))
            active_months = {
                int(m) for m in months_by_country.get(iso_a0, [])
                if str(m).strip()
            }
            threshold = float(thresholds.get(iso_a0, np.inf))
            if (
                iso_a0 in countries and
                int(mes) in active_months and
                float(pred_ens) >= threshold
            ):
                bounded_residual = float(np.clip(float(residual_peak), -clip, clip))
                pred_ens = max(0.0, pred_ens + alpha * bounded_residual)

        if (
            isinstance(self._peru_residual_correction, dict) and
            self._peru_residual_correction.get("enabled") and
            iso_a0 == "PER" and
            residual_peru is not None
        ):
            regions = {
                str(r).strip().lower()
                for r in self._peru_residual_correction.get("regions", [])
            }
            months = {
                int(m) for m in self._peru_residual_correction.get("months", [])
                if str(m).strip()
            }
            threshold = float(self._peru_residual_correction.get("threshold_pred", np.inf))
            clip = float(self._peru_residual_correction.get("clip", 0.0))
            alpha = float(self._peru_residual_correction.get("alpha", 0.0))
            dept_region = self._subregion_peru(adm_1_name)
            if (
                dept_region in regions and
                int(mes) in months and
                float(pred_ens) >= threshold
            ):
                bounded_residual = float(np.clip(float(residual_peru), -clip, clip))
                pred_ens = max(0.0, pred_ens + alpha * bounded_residual)

        result = {
            "prediccion_ml":       round(pred_ml, 4),
            "riesgo_ml":           self.calcular_nivel_riesgo(pred_ml, iso_a0, adm_1_name),
            "prediccion_lstm":     round(pred_lstm, 4) if pred_lstm is not None else None,
            "riesgo_lstm":         self.calcular_nivel_riesgo(pred_lstm, iso_a0, adm_1_name) if pred_lstm is not None else None,
            "prediccion_country_xgb": round(pred_country_xgb, 4) if pred_country_xgb is not None else None,
            "prediccion_rf":       round(pred_rf, 4) if pred_rf is not None else None,
            "prediccion_hgb":      round(pred_hgb, 4) if pred_hgb is not None else None,
            "prediccion_hgb_log_peak": round(pred_hgb_log_peak, 4) if pred_hgb_log_peak is not None else None,
            "prediccion_hgb_sqrt_peak": round(pred_hgb_sqrt_peak, 4) if pred_hgb_sqrt_peak is not None else None,
            "correccion_residual_peak": round(residual_peak, 4) if residual_peak is not None else None,
            "correccion_residual_peru": round(residual_peru, 4) if residual_peru is not None else None,
            "prediccion_ensemble": round(pred_ens, 4),
            "riesgo_ensemble":     self.calcular_nivel_riesgo(pred_ens, iso_a0, adm_1_name),
            "features_usadas":     {f: float(v) for f, v in zip(cols_feat, vector)},
        }
        if "shap_local" in res_ml:
            result["shap_local"] = res_ml["shap_local"]

        # Percentiles locales del departamento
        df_d = self.df_master[
            (self.df_master['iso_a0'] == iso_a0) &
            (self.df_master['adm_1_name'].str.upper() == adm_1_name_u)
        ]
        p25, p50, p90 = self.p25, self.p50, self.p90
        if not df_d.empty:
            p25 = float(df_d["incidencia_dengue"].quantile(0.25))
            p50 = max(float(df_d["incidencia_dengue"].quantile(0.50)), 0.5)
            p90 = max(float(df_d["incidencia_dengue"].quantile(0.90)), 5.0)
        result["percentiles_locales"] = {
            "p25": round(p25, 4),
            "p50": round(p50, 4),
            "p90": round(p90, 4),
        }

        return result

    # ─────────────────────────────────────────────────────────────
    # FEATURES SIN INFERENCIA (para pre-carga de sliders)
    # ─────────────────────────────────────────────────────────────

    def obtener_features_departamento(self, iso_a0, adm_1_name, ano=None, mes=None):
        """
        Construye el vector de features para un departamento sin correr
        ningún modelo (ni XGBoost ni LSTM). Usado por el frontend para
        pre-poblar los sliders al seleccionar un departamento.

        Returns:
            dict con 'features' (dict feature→valor) y 'percentiles_locales'.
        """
        iso_a0 = iso_a0.strip().upper()
        adm_1_name_u = adm_1_name.strip().upper()

        df_dept = self.df_master[
            (self.df_master['iso_a0'] == iso_a0) &
            (self.df_master['adm_1_name'].str.upper() == adm_1_name_u)
        ].sort_values(['ano', 'mes']).reset_index(drop=True)

        if df_dept.empty:
            raise ValueError(f"No se encontraron registros para {adm_1_name} ({iso_a0})")

        target_row = pd.DataFrame()
        if ano is not None and mes is not None:
            target_row = df_dept[(df_dept['ano'] == ano) & (df_dept['mes'] == mes)]
        if target_row.empty:
            target_row = df_dept.iloc[[-1]]

        base_record = target_row.iloc[0].to_dict()
        ref_idx = list(target_row.index)[0]
        ref_mes = int(base_record.get('mes', 1))

        cols_feat = self.agente_ml.cols_feat
        _ALWAYS_COMPUTED = {"mes_sin", "mes_cos", "incidencia_roll3", "incidencia_roll6"}
        vector = []
        for feat in cols_feat:
            val = None if feat in _ALWAYS_COMPUTED else base_record.get(feat)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                vector.append(val)
            elif feat.startswith("incidencia_expanding") or feat in {"incidencia_same_month_mean", "incidencia_roll3_std", "incidencia_roll6_std", "incidencia_roll3_max", "incidencia_roll6_max", "incidencia_diff1", "incidencia_diff3", "incidencia_accel1", "incidencia_growth1", "incidencia_growth_roll3", "dias_mes", "tmean_promedio", "amplitud_termica", "precipitacion_mensual", "temp_suitability", "precip_x_humedad", "tmean_roll3", "tmean_roll6", "precipitacion_mensual_roll3", "precipitacion_mensual_roll6", "humedad_roll3", "humedad_roll6", "temp_suitability_roll3", "temp_suitability_roll6"} or feat.startswith(("tmean_lag", "amplitud_lag", "precipitacion_mensual_lag", "temp_suitability_lag")) or feat.endswith("_same_month_mean") or feat.endswith("_anom_same_month") or feat.endswith("_ratio_same_month") or feat.startswith("oni_lag") or feat.startswith("pais_") or feat.startswith("dept_") or feat.startswith("oni_x_") or "_x_" in feat:
                vector.append(self._valor_feature(feat, df_dept, ref_idx, ref_mes, base_record, iso_a0, adm_1_name_u))
            elif "_lag" in feat:
                parts = feat.split("_lag")
                var_base = parts[0]
                lag_num = int(parts[1])
                lag_val = None
                if ref_idx >= lag_num:
                    if var_base == "incidencia_vecinos":
                        lag_row = df_dept.iloc[ref_idx - lag_num]
                        lag_ano = int(lag_row['ano'])
                        lag_mes = int(lag_row['mes'])
                        nbrs = self._neighbor_map.get((iso_a0, adm_1_name_u), [])
                        vals = [self._inc_lookup.get((iso_a0, n, lag_ano, lag_mes))
                                for n in nbrs]
                        vals = [v for v in vals if v is not None and not np.isnan(v)]
                        if vals:
                            lag_val = float(np.mean(vals))
                        else:
                            lag_val = self._inc_lookup.get(
                                (iso_a0, adm_1_name_u, lag_ano, lag_mes))
                    else:
                        map_vars = {
                            "tmax": "tmax_promedio", "tmin": "tmin_promedio",
                            "precipitacion": "precipitacion", "humedad": "humedad_promedio",
                            "incidencia": "incidencia_dengue",
                        }
                        col_real = map_vars.get(var_base, var_base)
                        if col_real in df_dept.columns:
                            lag_val = df_dept.loc[ref_idx - lag_num, col_real]
                if lag_val is None or (isinstance(lag_val, float) and np.isnan(lag_val)):
                    med = df_dept[df_dept['mes'] == ref_mes].median(numeric_only=True).to_dict()
                    lag_val = med.get(var_base, 0.0)
                vector.append(lag_val)
            elif feat == "incidencia_roll3":
                vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 3):ref_idx].values
                vector.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            elif feat == "incidencia_roll6":
                vals = df_dept['incidencia_dengue'].iloc[max(0, ref_idx - 6):ref_idx].values
                vector.append(float(np.mean(vals)) if len(vals) > 0 else 0.0)
            elif feat == "mes_sin":
                vector.append(float(np.sin(2 * np.pi * ref_mes / 12)))
            elif feat == "mes_cos":
                vector.append(float(np.cos(2 * np.pi * ref_mes / 12)))
            else:
                vector.append(0.0)

        features = {f: float(v) for f, v in zip(cols_feat, vector)}

        p25, p50, p90 = self.p25, self.p50, self.p90
        df_d = self.df_master[
            (self.df_master['iso_a0'] == iso_a0) &
            (self.df_master['adm_1_name'].str.upper() == adm_1_name_u)
        ]
        if not df_d.empty:
            p25 = float(df_d["incidencia_dengue"].quantile(0.25))
            p50 = max(float(df_d["incidencia_dengue"].quantile(0.50)), 0.5)
            p90 = max(float(df_d["incidencia_dengue"].quantile(0.90)), 5.0)

        return {
            "features": features,
            "percentiles_locales": {
                "p25": round(p25, 4),
                "p50": round(p50, 4),
                "p90": round(p90, 4),
            },
        }

    # ─────────────────────────────────────────────────────────────
    # SERVICIOS DE DATOS
    # ─────────────────────────────────────────────────────────────

    def obtener_metadatos_paises(self):
        """Retorna {pais: {iso_a0, departamentos[]}} de todos los países disponibles."""
        paises_dict = {}
        for row in self.df_master[['pais', 'iso_a0', 'adm_1_name']].drop_duplicates().itertuples():
            if row.pais not in paises_dict:
                paises_dict[row.pais] = {"iso_a0": row.iso_a0, "departamentos": []}
            if row.adm_1_name not in paises_dict[row.pais]["departamentos"]:
                paises_dict[row.pais]["departamentos"].append(row.adm_1_name)
        for p in paises_dict:
            paises_dict[p]["departamentos"].sort()
        return paises_dict

    def obtener_historico_departamento(self, iso_a0, adm_1_name):
        """Retorna la serie histórica mensual de un departamento."""
        iso_a0 = iso_a0.strip().upper()
        adm_1_name_u = adm_1_name.strip().upper()
        df_f = self.df_master[
            (self.df_master['iso_a0'] == iso_a0) &
            (self.df_master['adm_1_name'].str.upper() == adm_1_name_u)
        ].sort_values(['ano', 'mes']).reset_index(drop=True)
        records = []
        for r in df_f.itertuples():
            records.append({
                "fecha":         f"{r.ano}-{r.mes:02d}",
                "ano":           int(r.ano),
                "mes":           int(r.mes),
                "casos":         int(r.casos_dengue),
                "incidencia":    float(r.incidencia_dengue),
                "tmax":          float(r.tmax_promedio),
                "tmin":          float(r.tmin_promedio),
                "precipitacion": float(r.precipitacion),
                "humedad":       float(r.humedad_promedio),
            })
        return records

    def obtener_top_departamentos(self, n=5):
        """Retorna los n departamentos con mayor incidencia media histórica."""
        grp = (
            self.df_master
            .groupby(['adm_1_name', 'iso_a0', 'pais'])['incidencia_dengue']
            .agg(mean_incidencia='mean', max_incidencia='max')
            .reset_index()
            .nlargest(n, 'mean_incidencia')
        )
        max_mean = float(grp['mean_incidencia'].max()) or 1.0
        result = []
        for _, row in grp.iterrows():
            result.append({
                "name":            f"{row['adm_1_name'].title()} ({row['iso_a0']})",
                "adm_1_name":      row['adm_1_name'],
                "iso_a0":          row['iso_a0'],
                "pais":            row['pais'],
                "mean_incidencia": round(float(row['mean_incidencia']), 1),
                "max_incidencia":  round(float(row['max_incidencia']), 1),
                "pct":             round(float(row['mean_incidencia']) / max_mean * 100, 1),
            })
        return result

    def obtener_shap_global(self):
        """Retorna las importancias SHAP globales (Agente 3)."""
        return self.agente_ml.shap_importance

    def obtener_resumen_mapa(self):
        """
        Devuelve incidencia histórica media y nivel de riesgo por departamento para el mapa.
        Los percentiles se calculan sobre las medias departamentales (no sobre registros
        mensuales), para reflejar la distribución real de riesgo entre los 187 departamentos.
        """
        grp = (
            self.df_master
            .groupby(['iso_a0', 'adm_1_name'], as_index=False)['incidencia_dengue']
            .mean()
        )

        # Percentiles sobre medias departamentales → comparación continental justa
        # Se redondean a 1 decimal para evitar que valores ~0 queden mal clasificados
        means = grp['incidencia_dengue']
        p25 = round(float(means.quantile(0.25)), 1)
        p50 = round(float(means.quantile(0.50)), 1)
        p90 = round(float(means.quantile(0.90)), 1)

        result = []
        for row in grp.itertuples():
            m = round(float(row.incidencia_dengue), 1)
            if m <= p25:
                nivel, color = "Bajo",      "#10b981"
            elif m <= p50:
                nivel, color = "Moderado",  "#eab308"
            elif m <= p90:
                nivel, color = "Alto",      "#f97316"
            else:
                nivel, color = "Muy Alto",  "#ef4444"

            result.append({
                "iso_a0":          row.iso_a0,
                "adm_1_name":      row.adm_1_name,
                "mean_incidencia": m,
                "nivel":           nivel,
                "color":           color,
            })
        return result
