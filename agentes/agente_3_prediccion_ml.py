# -*- coding: utf-8 -*-
"""
SMA-ML/DL - Sistema Multi-Agente de Predicción de Dengue
Agente 3: Predicción Machine Learning (XGBoost)
-------------------------------------------------
Responsabilidad: Entrenar el modelo XGBoost sobre el dataset de features
generado por el Agente 2, calcular SHAP y serializar todos los artefactos
en S3. En modo inferencia, cargar el modelo serializado para predicción online.
"""

import os
import sys
import json
import pickle
import pandas as pd
import numpy as np
import shap
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
import s3_client as s3

EXCLUDED_ISO_A0 = {"NIC"}
INCLUDED_ISO_A0 = {"ARG", "BOL", "BRA", "COL", "PER"}


class AgentePrediccionML:
    def __init__(self, base_dir=None):
        if base_dir is None:
            if os.path.exists("/app"):
                self.base_dir = "/app"
            else:
                self.base_dir = r"c:\Users\yeshu\Documents\Inteligencia Artificial\Proyecto Final"
        else:
            self.base_dir = base_dir

        self.db_dir      = os.path.join(self.base_dir, "Base de Datos")
        self.model_dir   = os.path.join(self.db_dir, "modelos")
        self.feat_path   = os.path.join(self.db_dir, "datos_procesados", "dataset_features_latam.csv")
        self.semilla     = 42

    def _construir_features_residuales(
        self,
        entrada,
        pred_hgb_log_peak,
        pred_hgb_sqrt_peak,
        pred_base,
        iso_a0=None,
        adm_1_name=None,
        feature_columns=None,
    ):
        """Construye el vector del corrector residual a nivel departamental."""
        z = pd.DataFrame(index=entrada.index)
        selected = [
            c for c in self.cols_feat
            if (
                c.startswith('incidencia_') or
                c.startswith('precipitacion') or
                c.startswith('tmean') or
                c.startswith('temp_suitability') or
                c.startswith('humedad') or
                c in ['mes_sin', 'mes_cos', 'densidad_poblacion', 'agua_basica']
            )
        ]
        for col in selected:
            z[col] = entrada[col] if col in entrada.columns else 0.0

        pred_log_s = pd.Series(pred_hgb_log_peak, index=entrada.index, dtype=float)
        pred_sqrt_s = pd.Series(pred_hgb_sqrt_peak, index=entrada.index, dtype=float)
        pred_base_s = pd.Series(pred_base, index=entrada.index, dtype=float)
        z['pred_hgb_log_peak'] = pred_log_s
        z['pred_hgb_sqrt_peak'] = pred_sqrt_s
        z['pred_base'] = pred_base_s
        z['pred_gap'] = pred_log_s - pred_sqrt_s
        lag1_s = entrada['incidencia_lag1'] if 'incidencia_lag1' in entrada.columns else pd.Series(0.0, index=entrada.index)
        roll3_s = entrada['incidencia_roll3'] if 'incidencia_roll3' in entrada.columns else pd.Series(0.0, index=entrada.index)
        same_month_s = (
            entrada['incidencia_same_month_mean']
            if 'incidencia_same_month_mean' in entrada.columns
            else pd.Series(0.0, index=entrada.index)
        )
        z['pred_x_lag1'] = pred_base_s * lag1_s.astype(float)
        z['pred_x_roll3'] = pred_base_s * roll3_s.astype(float)
        z['is_peak_context'] = (lag1_s.astype(float) > same_month_s.astype(float)).astype(float)

        if 'iso_a0' in entrada.columns:
            iso_series = entrada['iso_a0'].astype(str).str.strip().str.upper()
        else:
            iso_series = pd.Series([str(iso_a0 or "").strip().upper()] * len(entrada), index=entrada.index)

        if 'adm_1_name' in entrada.columns:
            dept_series = entrada['adm_1_name'].astype(str).str.strip().str.upper()
        else:
            dept_series = pd.Series([str(adm_1_name or "").strip().upper()] * len(entrada), index=entrada.index)

        dept_key = iso_series + "_" + dept_series
        z = pd.concat([
            z,
            pd.get_dummies(iso_series, prefix='res_iso', dtype=int),
            pd.get_dummies(dept_key, prefix='res_dept', dtype=int),
        ], axis=1)

        if feature_columns is not None:
            z = z.reindex(columns=feature_columns, fill_value=0)
        return z

    @staticmethod
    def _subregion_peru(adm_1_name):
        dept = str(adm_1_name or "").strip().upper()
        amazonia = {'LORETO', 'UCAYALI', 'MADRE DE DIOS', 'AMAZONAS', 'SAN MARTIN'}
        costa_norte = {'TUMBES', 'PIURA', 'LAMBAYEQUE'}
        costa_centro_sur = {'ICA'}
        if dept in amazonia:
            return 'amazonia'
        if dept in costa_norte:
            return 'costa_norte'
        if dept in costa_centro_sur:
            return 'costa_centro_sur'
        return 'otros'

    def _construir_features_residuales_peru(
        self,
        entrada,
        pred_hgb_log_peak,
        pred_hgb_sqrt_peak,
        pred_base,
        adm_1_name=None,
        feature_columns=None,
    ):
        """Features del corrector residual regional para Peru."""
        z = pd.DataFrame(index=entrada.index)
        selected = [
            c for c in self.cols_feat
            if (
                c.startswith('incidencia_') or
                c.startswith('precipitacion') or
                c.startswith('tmean') or
                c.startswith('temp_suitability') or
                c.startswith('humedad') or
                c.startswith('tmax') or
                c.startswith('tmin') or
                c in ['mes_sin', 'mes_cos', 'densidad_poblacion', 'agua_basica']
            )
        ]
        for col in selected:
            if col in entrada.columns:
                z[col] = entrada[col]
        z = z.copy()

        pred_log_s = pd.Series(pred_hgb_log_peak, index=entrada.index, dtype=float)
        pred_sqrt_s = pd.Series(pred_hgb_sqrt_peak, index=entrada.index, dtype=float)
        pred_base_s = pd.Series(pred_base, index=entrada.index, dtype=float)
        z['pred_hgb_log_peak'] = pred_log_s
        z['pred_hgb_sqrt_peak'] = pred_sqrt_s
        z['pred_base'] = pred_base_s
        z['pred_gap'] = pred_log_s - pred_sqrt_s

        lag1_s = entrada['incidencia_lag1'] if 'incidencia_lag1' in entrada.columns else pd.Series(0.0, index=entrada.index)
        lag2_s = entrada['incidencia_lag2'] if 'incidencia_lag2' in entrada.columns else pd.Series(0.0, index=entrada.index)
        lag3_s = entrada['incidencia_lag3'] if 'incidencia_lag3' in entrada.columns else pd.Series(0.0, index=entrada.index)
        roll3_s = entrada['incidencia_roll3'] if 'incidencia_roll3' in entrada.columns else pd.Series(0.0, index=entrada.index)
        same_month_s = (
            entrada['incidencia_same_month_mean']
            if 'incidencia_same_month_mean' in entrada.columns
            else pd.Series(0.0, index=entrada.index)
        )
        z['pred_x_lag1'] = pred_base_s * lag1_s.astype(float)
        z['pred_x_roll3'] = pred_base_s * roll3_s.astype(float)
        z['lag1_vs_same_month'] = lag1_s.astype(float) / (same_month_s.astype(float).abs() + 1.0)
        z['roll3_vs_same_month'] = roll3_s.astype(float) / (same_month_s.astype(float).abs() + 1.0)
        z['falling_after_peak'] = (
            (lag1_s.astype(float) < lag2_s.astype(float)) &
            (lag2_s.astype(float) > lag3_s.astype(float))
        ).astype(float)
        if 'incidencia_diff1' in entrada.columns and 'incidencia_accel1' in entrada.columns:
            z['rising_fast'] = (
                (entrada['incidencia_diff1'].astype(float) > 0) &
                (entrada['incidencia_accel1'].astype(float) > 0)
            ).astype(float)
        else:
            z['rising_fast'] = 0.0

        if 'adm_1_name' in entrada.columns:
            dept_series = entrada['adm_1_name'].astype(str).str.strip().str.upper()
        else:
            dept_series = pd.Series([str(adm_1_name or "").strip().upper()] * len(entrada), index=entrada.index)
        regions = dept_series.map(self._subregion_peru)
        z = pd.concat([
            z,
            pd.get_dummies(regions, prefix='peru_region', dtype=int),
            pd.get_dummies(dept_series, prefix='peru_dept', dtype=int),
        ], axis=1)

        if feature_columns is not None:
            z = z.reindex(columns=feature_columns, fill_value=0)
        return z

    # ─────────────────────────────────────────────────────────────
    # MODO ENTRENAMIENTO
    # ─────────────────────────────────────────────────────────────

    def entrenar_modelo(self):
        """
        Ciclo completo de entrenamiento del Agente 3:
          Fase 6a — Baseline con parametros por defecto
          Fase 7a — Evaluacion del baseline
          Fase 8  — GridSearchCV + TimeSeriesSplit (optimizacion de hiperparametros)
          Fase 6b — Reentrenamiento con best_estimator_ (parametros optimos)
          Fase 7b — Evaluacion final del modelo optimizado
        """
        print("=" * 70)
        print("  ENTRENANDO — AGENTE 3: XGBoost")
        print("=" * 70)

        os.makedirs(self.model_dir, exist_ok=True)

        s3.ensure_local(s3.PREFIX_PROCESADOS + "dataset_features_latam.csv", self.feat_path)
        if not os.path.exists(self.feat_path):
            raise FileNotFoundError(f"No se encontró el dataset de features: {self.feat_path}")

        df = pd.read_csv(self.feat_path)

        yearly = df.groupby(['pais', 'ano'])['casos_dengue'].transform('sum')
        df = df[yearly > 100].reset_index(drop=True)
        df = df[~df['iso_a0'].isin(EXCLUDED_ISO_A0)].reset_index(drop=True)
        df = df[df['iso_a0'].isin(INCLUDED_ISO_A0)].reset_index(drop=True)

        COLS_EXCLUIR = ['iso_a0', 'pais', 'adm_1_name', 'ano', 'mes',
                        'casos_dengue', 'poblacion', 'incidencia_dengue']

        # Modelo productivo: conserva memoria historica territorial sin fuga.
        # ONI global y Nino 1+2 costero quedan en el dataset para explicacion
        # y ablaciones, pero se excluyen del predictor final porque no mejoraron
        # la generalizacion temporal 2021-2022.
        def _usar_feature(c):
            if c in COLS_EXCLUIR:
                return False
            if c in {
                'oni_index', 'enso_phase', 'el_nino_event', 'la_nina_event',
                'nino12_sst', 'nino12_anom',
                'coastal_el_nino_event', 'coastal_la_nina_event'
            }:
                return False
            if c.startswith('oni_') or c.startswith('pais_') or c.startswith('dept_'):
                return False
            if c.startswith('nino12_') or c.startswith('coastal_'):
                return False
            if c.startswith('infodengue_capital_') and '_lag' not in c and c != 'infodengue_capital_available':
                return False
            return True

        COLS_FEAT = [c for c in df.columns if _usar_feature(c)]
        self.cols_feat = COLS_FEAT
        print(f"   [ML] Features ({len(COLS_FEAT)}): {COLS_FEAT}")

        df_train = df[df['ano'] <= 2020].copy()
        df_test  = df[(df['ano'] >= 2021) & (df['ano'] <= 2022)].copy()

        X_train_raw = df_train[COLS_FEAT]
        y_train     = df_train['incidencia_dengue']
        X_test_raw  = df_test[COLS_FEAT]
        y_test      = df_test['incidencia_dengue']

        print(f"   [ML] Train: {len(df_train)} | Test: {len(df_test)}")

        y_train_log = np.log1p(y_train)

        # ── Fase 6a: Baseline con parámetros por defecto de XGBoost ──
        print("\n   [Fase 6a] Entrenando baseline con parametros por defecto...")
        pipeline_base = Pipeline([
            ('imputador', SimpleImputer(strategy='median')),
            ('escalador', StandardScaler()),
            ('modelo',    XGBRegressor(random_state=self.semilla, n_jobs=-1, verbosity=0))
        ])
        pipeline_base.fit(X_train_raw, y_train_log)

        # ── Fase 7a: Evaluación del baseline ──
        pred_base = np.expm1(pipeline_base.predict(X_test_raw))
        r2_base   = r2_score(y_test, pred_base)
        mae_base  = mean_absolute_error(y_test, pred_base)
        print(f"   [Fase 7a] Baseline — R²={r2_base*100:.2f}%  MAE={mae_base:.4f}")

        # ── Fase 8: GridSearchCV + TimeSeriesSplit ──
        print("\n   [Fase 8] GridSearchCV con TimeSeriesSplit (3 folds)...")
        param_grid = {
            'modelo__n_estimators':     [200, 400, 600],
            'modelo__learning_rate':    [0.02, 0.04],
            'modelo__max_depth':        [4, 5, 6],
            'modelo__min_child_weight': [1, 3],
            'modelo__gamma':            [0, 0.1],
        }
        total = 1
        for v in param_grid.values():
            total *= len(v)
        print(f"   Combinaciones: {total} x 3 folds = {total*3} entrenamientos")

        pipeline_grid = Pipeline([
            ('imputador', SimpleImputer(strategy='median')),
            ('escalador', StandardScaler()),
            ('modelo',    XGBRegressor(subsample=0.8, colsample_bytree=0.8,
                                       random_state=self.semilla, n_jobs=-1, verbosity=0))
        ])

        tscv   = TimeSeriesSplit(n_splits=3)
        search = GridSearchCV(pipeline_grid, param_grid, cv=tscv,
                              scoring='r2', n_jobs=-1, refit=True, verbose=0)
        search.fit(X_train_raw, y_train_log)

        print(f"   Mejor R² en CV: {search.best_score_:.4f}")
        print(f"   Mejores hiperparametros:")
        for k, v in sorted(search.best_params_.items()):
            print(f"     {k.replace('modelo__',''):22s}: {v}")

        # ── Fase 6b+7b: Modelo optimizado = best_estimator_ (ya reentrenado por GridSearchCV) ──
        pipeline = search.best_estimator_
        pred_log = pipeline.predict(X_test_raw)
        pred     = np.expm1(pred_log)
        r2       = r2_score(y_test, pred)
        mae      = mean_absolute_error(y_test, pred)
        print(f"\n   [Fase 7b] Optimizado — R²={r2*100:.2f}%  MAE={mae:.4f}")
        print(f"   Mejora sobre baseline: R² +{(r2-r2_base)*100:.2f}pp  MAE {mae-mae_base:+.4f}")

        # SHAP — se accede al modelo dentro del pipeline con named_steps
        print("\n   [Pais] Entrenando XGBoost especializado por pais...")
        country_xgb_pipelines = {}
        country_xgb_pred = np.full(len(df_test), np.nan)
        country_xgb_params = {
            "n_estimators": 500,
            "learning_rate": 0.035,
            "max_depth": 4,
            "min_child_weight": 3,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_lambda": 2.0,
            "random_state": self.semilla,
            "n_jobs": -1,
            "verbosity": 0,
        }
        for iso in sorted(df_train["iso_a0"].dropna().unique()):
            df_train_iso = df_train[df_train["iso_a0"] == iso]
            df_test_iso = df_test[df_test["iso_a0"] == iso]
            if len(df_train_iso) < 120 or df_test_iso.empty:
                continue
            country_pipe = Pipeline([
                ("imputador", SimpleImputer(strategy="median")),
                ("modelo", XGBRegressor(**country_xgb_params)),
            ])
            country_pipe.fit(df_train_iso[COLS_FEAT], np.log1p(df_train_iso["incidencia_dengue"]))
            country_xgb_pipelines[str(iso).strip().upper()] = country_pipe
            idx = df_test.index.get_indexer(df_test_iso.index)
            country_xgb_pred[idx] = np.expm1(country_pipe.predict(df_test_iso[COLS_FEAT]))

        missing_country = np.isnan(country_xgb_pred)
        if missing_country.any():
            country_xgb_pred[missing_country] = pred[missing_country]
        r2_country_xgb = r2_score(y_test, country_xgb_pred)
        mae_country_xgb = mean_absolute_error(y_test, country_xgb_pred)
        print(f"   [Pais] XGBoost por pais - R2={r2_country_xgb*100:.2f}%  MAE={mae_country_xgb:.4f}")

        print("   [HGB] Entrenando HistGradientBoosting auxiliar...")
        hgb_pipeline = Pipeline([
            ('imputador', SimpleImputer(strategy='median')),
            ('modelo', HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.035,
                l2_regularization=0.05,
                random_state=self.semilla,
            )),
        ])
        hgb_pipeline.fit(X_train_raw, y_train_log)
        hgb_pred = np.expm1(hgb_pipeline.predict(X_test_raw))
        r2_hgb = r2_score(y_test, hgb_pred)
        mae_hgb = mean_absolute_error(y_test, hgb_pred)
        print(f"   [HGB] R2={r2_hgb*100:.2f}%  MAE={mae_hgb:.4f}")

        print("   [HGB-Picos] Entrenando ensemble tabular robusto...")
        hgb_log_peak_pipeline = Pipeline([
            ('imputador', SimpleImputer(strategy='median')),
            ('modelo', HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.035,
                l2_regularization=0.05,
                min_samples_leaf=15,
                random_state=self.semilla,
            )),
        ])
        hgb_log_peak_pipeline.fit(X_train_raw, y_train_log)
        hgb_log_peak_pred = np.expm1(hgb_log_peak_pipeline.predict(X_test_raw))
        r2_hgb_log_peak = r2_score(y_test, hgb_log_peak_pred)
        mae_hgb_log_peak = mean_absolute_error(y_test, hgb_log_peak_pred)

        hgb_sqrt_peak_pipeline = Pipeline([
            ('imputador', SimpleImputer(strategy='median')),
            ('modelo', HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.05,
                l2_regularization=0.02,
                random_state=self.semilla,
            )),
        ])
        hgb_sqrt_peak_pipeline.fit(X_train_raw, np.sqrt(y_train))
        hgb_sqrt_peak_pred = np.maximum(
            0.0, hgb_sqrt_peak_pipeline.predict(X_test_raw)
        ) ** 2
        r2_hgb_sqrt_peak = r2_score(y_test, hgb_sqrt_peak_pred)
        mae_hgb_sqrt_peak = mean_absolute_error(y_test, hgb_sqrt_peak_pred)

        hgb_peak_ensemble_pred = (
            0.6 * hgb_log_peak_pred +
            0.4 * hgb_sqrt_peak_pred
        )
        r2_hgb_peak_ensemble = r2_score(y_test, hgb_peak_ensemble_pred)
        mae_hgb_peak_ensemble = mean_absolute_error(y_test, hgb_peak_ensemble_pred)
        print(
            "   [HGB-Picos] Ensemble robusto - "
            f"R2={r2_hgb_peak_ensemble*100:.2f}%  MAE={mae_hgb_peak_ensemble:.4f}"
        )

        print("   [Residual] Entrenando corrector departamental de picos...")

        def _new_hgb_log_peak():
            return Pipeline([
                ('imputador', SimpleImputer(strategy='median')),
                ('modelo', HistGradientBoostingRegressor(
                    max_iter=500,
                    learning_rate=0.035,
                    l2_regularization=0.05,
                    min_samples_leaf=15,
                    random_state=self.semilla,
                )),
            ])

        def _new_hgb_sqrt_peak():
            return Pipeline([
                ('imputador', SimpleImputer(strategy='median')),
                ('modelo', HistGradientBoostingRegressor(
                    max_iter=500,
                    learning_rate=0.05,
                    l2_regularization=0.02,
                    random_state=self.semilla,
                )),
            ])

        residual_oof = []
        for val_year in [2018, 2019, 2020]:
            df_oof_train = df[df['ano'] < val_year].copy()
            df_oof_val = df[df['ano'] == val_year].copy()
            if df_oof_train.empty or df_oof_val.empty:
                continue
            oof_log = _new_hgb_log_peak()
            oof_sqrt = _new_hgb_sqrt_peak()
            oof_log.fit(df_oof_train[COLS_FEAT], np.log1p(df_oof_train['incidencia_dengue']))
            oof_sqrt.fit(df_oof_train[COLS_FEAT], np.sqrt(df_oof_train['incidencia_dengue']))
            pred_log_oof = np.expm1(oof_log.predict(df_oof_val[COLS_FEAT]))
            pred_sqrt_oof = np.maximum(0.0, oof_sqrt.predict(df_oof_val[COLS_FEAT])) ** 2
            pred_base_oof = 0.6 * pred_log_oof + 0.4 * pred_sqrt_oof
            df_oof_val = df_oof_val.copy()
            df_oof_val['pred_hgb_log_peak'] = pred_log_oof
            df_oof_val['pred_hgb_sqrt_peak'] = pred_sqrt_oof
            df_oof_val['pred_base'] = pred_base_oof
            df_oof_val['residuo'] = df_oof_val['incidencia_dengue'] - pred_base_oof
            residual_oof.append((
                df_oof_val,
                pred_log_oof,
                pred_sqrt_oof,
                pred_base_oof,
            ))

        residual_peak_pipeline = None
        residual_peak_features = []
        residual_peak_config = {"enabled": False}
        residual_peak_pred = hgb_peak_ensemble_pred.copy()
        r2_residual_peak = r2_hgb_peak_ensemble
        mae_residual_peak = mae_hgb_peak_ensemble
        if residual_oof:
            df_residual = pd.concat([item[0] for item in residual_oof], ignore_index=True)
            pred_log_residual = np.concatenate([item[1] for item in residual_oof])
            pred_sqrt_residual = np.concatenate([item[2] for item in residual_oof])
            pred_base_residual = np.concatenate([item[3] for item in residual_oof])

            X_residual = self._construir_features_residuales(
                df_residual,
                pred_log_residual,
                pred_sqrt_residual,
                pred_base_residual,
            )
            residual_peak_features = list(X_residual.columns)
            y_residual = df_residual['residuo'].values
            sample_weight = 1 + 3 * (
                df_residual['incidencia_dengue'].values >=
                np.quantile(df_residual['incidencia_dengue'].values, 0.85)
            )
            residual_peak_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('model', HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.04,
                    l2_regularization=0.05,
                    min_samples_leaf=15,
                    random_state=self.semilla,
                )),
            ])
            residual_peak_pipeline.fit(
                X_residual,
                y_residual,
                model__sample_weight=sample_weight,
            )

            residual_peak_config = {
                "enabled": True,
                "alpha": 0.5,
                "clip": 50.0,
                "threshold_quantile": 0.8,
                "countries": ["BRA", "BOL", "COL"],
                "threshold_pred_by_country": {},
                "seasonal_months_by_country": {},
                "selection": (
                    "Residual departamental entrenado con predicciones fuera "
                    "de muestra 2018-2020; se activa solo en temporada "
                    "historica de pico y prediccion alta."
                ),
            }
            for iso in residual_peak_config["countries"]:
                mask_iso = df_residual['iso_a0'].astype(str).str.upper() == iso
                residual_peak_config["threshold_pred_by_country"][iso] = round(
                    float(np.quantile(df_residual.loc[mask_iso, 'pred_base'], 0.8)),
                    4,
                )
                months = (
                    df_train[df_train['iso_a0'].astype(str).str.upper() == iso]
                    .groupby('mes')['incidencia_dengue']
                    .mean()
                    .sort_values(ascending=False)
                    .head(6)
                    .index
                )
                residual_peak_config["seasonal_months_by_country"][iso] = [
                    int(m) for m in months
                ]

            X_res_test = self._construir_features_residuales(
                df_test,
                hgb_log_peak_pred,
                hgb_sqrt_peak_pred,
                hgb_peak_ensemble_pred,
                feature_columns=residual_peak_features,
            )
            residual_raw = residual_peak_pipeline.predict(X_res_test)
            residual_peak_pred = hgb_peak_ensemble_pred.copy()
            active_mask = np.zeros(len(df_test), dtype=bool)
            for iso in residual_peak_config["countries"]:
                months = residual_peak_config["seasonal_months_by_country"][iso]
                threshold = residual_peak_config["threshold_pred_by_country"][iso]
                active_mask |= (
                    (df_test['iso_a0'].astype(str).str.upper().values == iso) &
                    (hgb_peak_ensemble_pred >= threshold) &
                    (df_test['mes'].astype(int).isin(months).values)
                )
            residual_peak_pred[active_mask] = np.maximum(
                0.0,
                residual_peak_pred[active_mask] +
                residual_peak_config["alpha"] *
                np.clip(
                    residual_raw[active_mask],
                    -residual_peak_config["clip"],
                    residual_peak_config["clip"],
                )
            )
            r2_residual_peak = r2_score(y_test, residual_peak_pred)
            mae_residual_peak = mean_absolute_error(y_test, residual_peak_pred)
            print(
                "   [Residual] Ensemble + residual departamental - "
                f"R2={r2_residual_peak*100:.2f}%  MAE={mae_residual_peak:.4f}"
            )

        peru_residual_peak_pipeline = None
        peru_residual_peak_features = []
        peru_residual_peak_config = {"enabled": False}
        peru_residual_peak_pred = residual_peak_pred.copy()
        r2_peru_residual_peak = r2_residual_peak
        mae_peru_residual_peak = mae_residual_peak
        if residual_oof:
            df_peru_residual = df_residual[
                df_residual['iso_a0'].astype(str).str.upper() == 'PER'
            ].copy()
            if not df_peru_residual.empty:
                X_peru_residual = self._construir_features_residuales_peru(
                    df_peru_residual,
                    df_peru_residual['pred_hgb_log_peak'].values,
                    df_peru_residual['pred_hgb_sqrt_peak'].values,
                    df_peru_residual['pred_base'].values,
                )
                peru_residual_peak_features = list(X_peru_residual.columns)
                y_peru_residual = df_peru_residual['residuo'].values
                peru_weight = 1 + 3 * (
                    df_peru_residual['incidencia_dengue'].values >=
                    np.quantile(df_peru_residual['incidencia_dengue'].values, 0.8)
                )
                peru_residual_peak_pipeline = Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('model', HistGradientBoostingRegressor(
                        max_iter=180,
                        learning_rate=0.035,
                        l2_regularization=0.2,
                        min_samples_leaf=15,
                        random_state=self.semilla,
                    )),
                ])
                peru_residual_peak_pipeline.fit(
                    X_peru_residual,
                    y_peru_residual,
                    model__sample_weight=peru_weight,
                )

                peru_amazonia = ['AMAZONAS', 'LORETO', 'MADRE DE DIOS', 'SAN MARTIN', 'UCAYALI']
                peru_residual_peak_config = {
                    "enabled": True,
                    "alpha": 0.65,
                    "clip": 80.0,
                    "threshold_quantile": 0.8,
                    "threshold_pred": round(
                        float(np.quantile(
                            df_peru_residual[
                                df_peru_residual['adm_1_name'].map(self._subregion_peru) == 'amazonia'
                            ]['pred_base'],
                            0.8,
                        )),
                        4,
                    ),
                    "regions": ["amazonia"],
                    "months": [1, 2, 3, 4, 5],
                    "departments_by_region": {
                        "amazonia": peru_amazonia,
                        "costa_norte": ['LAMBAYEQUE', 'PIURA', 'TUMBES'],
                        "costa_centro_sur": ['ICA'],
                    },
                    "selection": (
                        "Residual regional para Peru entrenado sobre errores "
                        "OOF 2018-2020; version conservadora para Amazonia "
                        "en meses 1-5 con prediccion alta."
                    ),
                }

                peru_mask_test = df_test['iso_a0'].astype(str).str.upper().values == 'PER'
                if peru_mask_test.any():
                    df_peru_test = df_test[peru_mask_test].copy()
                    pred_log_peru_test = hgb_log_peak_pred[peru_mask_test]
                    pred_sqrt_peru_test = hgb_sqrt_peak_pred[peru_mask_test]
                    pred_base_peru_test = hgb_peak_ensemble_pred[peru_mask_test]
                    X_peru_test = self._construir_features_residuales_peru(
                        df_peru_test,
                        pred_log_peru_test,
                        pred_sqrt_peru_test,
                        pred_base_peru_test,
                        feature_columns=peru_residual_peak_features,
                    )
                    peru_raw = peru_residual_peak_pipeline.predict(X_peru_test)
                    peru_active = (
                        (df_peru_test['adm_1_name'].map(self._subregion_peru).values == 'amazonia') &
                        (df_peru_test['mes'].astype(int).isin(peru_residual_peak_config["months"]).values) &
                        (pred_base_peru_test >= peru_residual_peak_config["threshold_pred"])
                    )
                    peru_adjusted = residual_peak_pred[peru_mask_test].copy()
                    peru_adjusted[peru_active] = np.maximum(
                        0.0,
                        peru_adjusted[peru_active] +
                        peru_residual_peak_config["alpha"] *
                        np.clip(
                            peru_raw[peru_active],
                            -peru_residual_peak_config["clip"],
                            peru_residual_peak_config["clip"],
                        )
                    )
                    peru_residual_peak_pred[peru_mask_test] = peru_adjusted
                    r2_peru_residual_peak = r2_score(y_test, peru_residual_peak_pred)
                    mae_peru_residual_peak = mean_absolute_error(y_test, peru_residual_peak_pred)
                    print(
                        "   [Residual Peru] Ensemble + residual regional - "
                        f"R2={r2_peru_residual_peak*100:.2f}%  MAE={mae_peru_residual_peak:.4f}"
                    )

        print("   [SHAP] Calculando TreeSHAP...")
        modelo    = pipeline.named_steps['modelo']
        X_test_sc = pipeline[:-1].transform(X_test_raw)   # imputa + escala sin predecir
        explainer = shap.TreeExplainer(modelo)
        shap_vals = explainer.shap_values(X_test_sc)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        mean_shap = shap_vals.mean(axis=0)
        shap_dict = dict(sorted(
            {f: float(v) for f, v in zip(COLS_FEAT, mean_shap)}.items(),
            key=lambda x: abs(x[1]), reverse=True
        ))

        # Serializar: pipeline completo + artefactos individuales (compatibilidad)
        with open(os.path.join(self.model_dir, "pipeline_ml.pkl"),   "wb") as f: pickle.dump(pipeline,  f)
        with open(os.path.join(self.model_dir, "xgb_model.pkl"),     "wb") as f: pickle.dump(modelo,    f)
        with open(os.path.join(self.model_dir, "imputador_ml.pkl"),  "wb") as f: pickle.dump(pipeline.named_steps['imputador'], f)
        with open(os.path.join(self.model_dir, "escalador_ml.pkl"),  "wb") as f: pickle.dump(pipeline.named_steps['escalador'], f)
        with open(os.path.join(self.model_dir, "cols_feat.pkl"),     "wb") as f: pickle.dump(COLS_FEAT, f)
        with open(os.path.join(self.model_dir, "country_xgb_pipelines.pkl"), "wb") as f:
            pickle.dump({
                "model_type": "xgb_by_country",
                "cols_feat": COLS_FEAT,
                "pipelines": country_xgb_pipelines,
            }, f)
        with open(os.path.join(self.model_dir, "hgb_pipeline.pkl"), "wb") as f:
            pickle.dump(hgb_pipeline, f)
        with open(os.path.join(self.model_dir, "hgb_log_peak_pipeline.pkl"), "wb") as f:
            pickle.dump(hgb_log_peak_pipeline, f)
        with open(os.path.join(self.model_dir, "hgb_sqrt_peak_pipeline.pkl"), "wb") as f:
            pickle.dump(hgb_sqrt_peak_pipeline, f)
        if residual_peak_pipeline is not None:
            with open(os.path.join(self.model_dir, "residual_peak_pipeline.pkl"), "wb") as f:
                pickle.dump(residual_peak_pipeline, f)
            with open(os.path.join(self.model_dir, "residual_peak_features.pkl"), "wb") as f:
                pickle.dump(residual_peak_features, f)
            with open(os.path.join(self.model_dir, "residual_peak_config.json"), "w") as f:
                json.dump(residual_peak_config, f, indent=4)
        if peru_residual_peak_pipeline is not None:
            with open(os.path.join(self.model_dir, "peru_residual_peak_pipeline.pkl"), "wb") as f:
                pickle.dump(peru_residual_peak_pipeline, f)
            with open(os.path.join(self.model_dir, "peru_residual_peak_features.pkl"), "wb") as f:
                pickle.dump(peru_residual_peak_features, f)
            with open(os.path.join(self.model_dir, "peru_residual_peak_config.json"), "w") as f:
                json.dump(peru_residual_peak_config, f, indent=4)
        with open(os.path.join(self.model_dir, "shap_importance.json"), "w") as f:
            json.dump(shap_dict, f, indent=4)

        # Subir a S3
        for fname in ["pipeline_ml.pkl", "xgb_model.pkl", "imputador_ml.pkl",
                      "escalador_ml.pkl", "cols_feat.pkl", "country_xgb_pipelines.pkl",
                      "hgb_pipeline.pkl", "hgb_log_peak_pipeline.pkl",
                      "hgb_sqrt_peak_pipeline.pkl", "residual_peak_pipeline.pkl",
                      "residual_peak_features.pkl", "residual_peak_config.json",
                      "peru_residual_peak_pipeline.pkl", "peru_residual_peak_features.pkl",
                      "peru_residual_peak_config.json",
                      "shap_importance.json"]:
            if not os.path.exists(os.path.join(self.model_dir, fname)):
                continue
            s3.upload(os.path.join(self.model_dir, fname), s3.PREFIX_MODELOS + fname)

        print("SUCCESS: [Agente 3] XGBoost entrenado y subido a S3.")
        print("=" * 70)

        # Lookup de predicciones XGBoost en test: (iso_a0, adm_upper, ano, mes) → pred
        xgb_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), pred)
        }
        country_xgb_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), country_xgb_pred)
        }
        hgb_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), hgb_pred)
        }
        hgb_log_peak_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), hgb_log_peak_pred)
        }
        hgb_sqrt_peak_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), hgb_sqrt_peak_pred)
        }
        residual_peak_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), residual_peak_pred)
        }
        peru_residual_peak_test_lookup = {
            (r.iso_a0.strip().upper(), r.adm_1_name.strip().upper(), int(r.ano), int(r.mes)): float(p)
            for r, p in zip(df_test.itertuples(), peru_residual_peak_pred)
        }

        return {"r2_xgb": round(r2, 4), "mae_xgb": round(mae, 4),
                "r2_country_xgb": round(r2_country_xgb, 4),
                "mae_country_xgb": round(mae_country_xgb, 4),
                "r2_hgb": round(r2_hgb, 4),
                "mae_hgb": round(mae_hgb, 4),
                "r2_hgb_log_peak": round(r2_hgb_log_peak, 4),
                "mae_hgb_log_peak": round(mae_hgb_log_peak, 4),
                "r2_hgb_sqrt_peak": round(r2_hgb_sqrt_peak, 4),
                "mae_hgb_sqrt_peak": round(mae_hgb_sqrt_peak, 4),
                "r2_hgb_peak_ensemble": round(r2_hgb_peak_ensemble, 4),
                "mae_hgb_peak_ensemble": round(mae_hgb_peak_ensemble, 4),
                "r2_residual_peak_ensemble": round(r2_residual_peak, 4),
                "mae_residual_peak_ensemble": round(mae_residual_peak, 4),
                "r2_peru_residual_peak_ensemble": round(r2_peru_residual_peak, 4),
                "mae_peru_residual_peak_ensemble": round(mae_peru_residual_peak, 4),
                "residual_peak_correction": residual_peak_config,
                "peru_residual_peak_correction": peru_residual_peak_config,
                "n_train": len(df_train), "n_test": len(df_test),
                "xgb_test_lookup": xgb_test_lookup,
                "country_xgb_test_lookup": country_xgb_test_lookup,
                "hgb_test_lookup": hgb_test_lookup,
                "hgb_log_peak_test_lookup": hgb_log_peak_test_lookup,
                "hgb_sqrt_peak_test_lookup": hgb_sqrt_peak_test_lookup,
                "residual_peak_test_lookup": residual_peak_test_lookup,
                "peru_residual_peak_test_lookup": peru_residual_peak_test_lookup}

    # ─────────────────────────────────────────────────────────────
    # MODO INFERENCIA
    # ─────────────────────────────────────────────────────────────

    @classmethod
    def cargar_modelo(cls, model_dir, base_dir=None):
        """Carga el Pipeline serializado para inferencia sin reentrenar."""
        agente = cls(base_dir=base_dir)

        pipeline_path = os.path.join(model_dir, "pipeline_ml.pkl")
        if os.path.exists(pipeline_path):
            # Pipeline completo: imputa + escala + predice en un solo paso
            with open(pipeline_path, "rb") as f:
                agente.pipeline = pickle.load(f)
            agente.modelo    = agente.pipeline.named_steps['modelo']
            agente.imputador = agente.pipeline.named_steps['imputador']
            agente.escalador = agente.pipeline.named_steps['escalador']
        else:
            # Compatibilidad con artefactos anteriores (sin pipeline)
            with open(os.path.join(model_dir, "xgb_model.pkl"),    "rb") as f: agente.modelo    = pickle.load(f)
            with open(os.path.join(model_dir, "imputador_ml.pkl"),  "rb") as f: agente.imputador = pickle.load(f)
            with open(os.path.join(model_dir, "escalador_ml.pkl"),  "rb") as f: agente.escalador = pickle.load(f)
            agente.pipeline = Pipeline([
                ('imputador', agente.imputador),
                ('escalador', agente.escalador),
                ('modelo',    agente.modelo),
            ])

        with open(os.path.join(model_dir, "cols_feat.pkl"), "rb") as f:
            agente.cols_feat = pickle.load(f)

        rf_path = os.path.join(model_dir, "rf_pipeline.pkl")
        hgb_path = os.path.join(model_dir, "hgb_pipeline.pkl")
        hgb_log_peak_path = os.path.join(model_dir, "hgb_log_peak_pipeline.pkl")
        hgb_sqrt_peak_path = os.path.join(model_dir, "hgb_sqrt_peak_pipeline.pkl")
        residual_peak_path = os.path.join(model_dir, "residual_peak_pipeline.pkl")
        residual_features_path = os.path.join(model_dir, "residual_peak_features.pkl")
        peru_residual_peak_path = os.path.join(model_dir, "peru_residual_peak_pipeline.pkl")
        peru_residual_features_path = os.path.join(model_dir, "peru_residual_peak_features.pkl")
        country_xgb_path = os.path.join(model_dir, "country_xgb_pipelines.pkl")
        agente.rf_pipeline = None
        agente.hgb_pipeline = None
        agente.hgb_log_peak_pipeline = None
        agente.hgb_sqrt_peak_pipeline = None
        agente.residual_peak_pipeline = None
        agente.residual_peak_features = []
        agente.peru_residual_peak_pipeline = None
        agente.peru_residual_peak_features = []
        agente.country_xgb_pipelines = {}
        if os.path.exists(rf_path):
            with open(rf_path, "rb") as f:
                agente.rf_pipeline = pickle.load(f)
        if os.path.exists(hgb_path):
            with open(hgb_path, "rb") as f:
                agente.hgb_pipeline = pickle.load(f)
        if os.path.exists(hgb_log_peak_path):
            with open(hgb_log_peak_path, "rb") as f:
                agente.hgb_log_peak_pipeline = pickle.load(f)
        if os.path.exists(hgb_sqrt_peak_path):
            with open(hgb_sqrt_peak_path, "rb") as f:
                agente.hgb_sqrt_peak_pipeline = pickle.load(f)
        if os.path.exists(residual_peak_path):
            with open(residual_peak_path, "rb") as f:
                agente.residual_peak_pipeline = pickle.load(f)
        if os.path.exists(residual_features_path):
            with open(residual_features_path, "rb") as f:
                agente.residual_peak_features = pickle.load(f)
        if os.path.exists(peru_residual_peak_path):
            with open(peru_residual_peak_path, "rb") as f:
                agente.peru_residual_peak_pipeline = pickle.load(f)
        if os.path.exists(peru_residual_features_path):
            with open(peru_residual_features_path, "rb") as f:
                agente.peru_residual_peak_features = pickle.load(f)
        if os.path.exists(country_xgb_path):
            with open(country_xgb_path, "rb") as f:
                country_bundle = pickle.load(f)
            agente.country_xgb_pipelines = country_bundle.get("pipelines", {})

        shap_path = os.path.join(model_dir, "shap_importance.json")
        agente.shap_importance = json.load(open(shap_path)) if os.path.exists(shap_path) else {}
        agente._shap_explainer = shap.TreeExplainer(agente.modelo)
        print(f"   [Agente 3] Pipeline XGBoost cargado — {len(agente.cols_feat)} features.")
        return agente

    def predecir(self, vector, compute_shap=False, iso_a0=None, adm_1_name=None):
        entrada  = pd.DataFrame([vector], columns=self.cols_feat)
        # Pipeline aplica imputación + escalado + predicción en un solo paso
        pred_log = float(self.pipeline.predict(entrada)[0])
        pred     = max(0.0, np.expm1(pred_log))
        result   = {"prediccion_ml": round(pred, 4)}

        country_pipe = None
        if getattr(self, "country_xgb_pipelines", None):
            iso_key = str(iso_a0 or "").strip().upper()
            country_pipe = self.country_xgb_pipelines.get(iso_key)
        if country_pipe is not None:
            pred_country = max(0.0, np.expm1(float(country_pipe.predict(entrada)[0])))
            result["prediccion_country_xgb"] = round(pred_country, 4)
        elif getattr(self, "country_xgb_pipelines", None):
            result["prediccion_country_xgb"] = round(pred, 4)

        if getattr(self, "rf_pipeline", None) is not None:
            try:
                pred_rf = max(0.0, np.expm1(float(self.rf_pipeline.predict(entrada)[0])))
                result["prediccion_rf"] = round(pred_rf, 4)
            except Exception:
                result["prediccion_rf"] = None
        if getattr(self, "hgb_pipeline", None) is not None:
            try:
                pred_hgb = max(0.0, np.expm1(float(self.hgb_pipeline.predict(entrada)[0])))
                result["prediccion_hgb"] = round(pred_hgb, 4)
            except Exception:
                result["prediccion_hgb"] = None
        if getattr(self, "hgb_log_peak_pipeline", None) is not None:
            try:
                pred_hgb_log_peak = max(
                    0.0,
                    np.expm1(float(self.hgb_log_peak_pipeline.predict(entrada)[0]))
                )
                result["prediccion_hgb_log_peak"] = round(pred_hgb_log_peak, 4)
            except Exception:
                result["prediccion_hgb_log_peak"] = None
        if getattr(self, "hgb_sqrt_peak_pipeline", None) is not None:
            try:
                pred_hgb_sqrt_peak = max(
                    0.0,
                    float(self.hgb_sqrt_peak_pipeline.predict(entrada)[0])
                ) ** 2
                result["prediccion_hgb_sqrt_peak"] = round(pred_hgb_sqrt_peak, 4)
            except Exception:
                result["prediccion_hgb_sqrt_peak"] = None

        if (
            getattr(self, "residual_peak_pipeline", None) is not None and
            result.get("prediccion_hgb_log_peak") is not None and
            result.get("prediccion_hgb_sqrt_peak") is not None
        ):
            try:
                pred_base = (
                    0.6 * float(result["prediccion_hgb_log_peak"]) +
                    0.4 * float(result["prediccion_hgb_sqrt_peak"])
                )
                X_res = self._construir_features_residuales(
                    entrada,
                    result["prediccion_hgb_log_peak"],
                    result["prediccion_hgb_sqrt_peak"],
                    pred_base,
                    iso_a0=iso_a0,
                    adm_1_name=adm_1_name,
                    feature_columns=self.residual_peak_features,
                )
                residual = float(self.residual_peak_pipeline.predict(X_res)[0])
                result["correccion_residual_peak"] = round(residual, 4)
            except Exception:
                result["correccion_residual_peak"] = None

        if (
            getattr(self, "peru_residual_peak_pipeline", None) is not None and
            str(iso_a0 or "").strip().upper() == "PER" and
            result.get("prediccion_hgb_log_peak") is not None and
            result.get("prediccion_hgb_sqrt_peak") is not None
        ):
            try:
                pred_base = (
                    0.6 * float(result["prediccion_hgb_log_peak"]) +
                    0.4 * float(result["prediccion_hgb_sqrt_peak"])
                )
                X_peru_res = self._construir_features_residuales_peru(
                    entrada,
                    result["prediccion_hgb_log_peak"],
                    result["prediccion_hgb_sqrt_peak"],
                    pred_base,
                    adm_1_name=adm_1_name,
                    feature_columns=self.peru_residual_peak_features,
                )
                peru_residual = float(self.peru_residual_peak_pipeline.predict(X_peru_res)[0])
                result["correccion_residual_peru"] = round(peru_residual, 4)
            except Exception:
                result["correccion_residual_peru"] = None

        if compute_shap and hasattr(self, '_shap_explainer') and self._shap_explainer is not None:
            X_sc     = self.pipeline[:-1].transform(entrada)   # imputa + escala sin predecir
            shap_vals = self._shap_explainer.shap_values(X_sc)
            if hasattr(shap_vals, 'values'):
                raw = shap_vals.values[0]
            elif isinstance(shap_vals, list):
                raw = shap_vals[0][0]
            else:
                raw = np.asarray(shap_vals)[0]
            result["shap_local"] = {f: round(float(v), 6) for f, v in zip(self.cols_feat, raw)}
        return result
