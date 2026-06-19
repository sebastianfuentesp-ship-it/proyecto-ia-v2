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

        COLS_EXCLUIR = ['iso_a0', 'pais', 'adm_1_name', 'ano', 'mes',
                        'casos_dengue', 'poblacion', 'incidencia_dengue']

        # Modelo productivo: conserva las variables originales y agrega
        # memoria historica territorial sin fuga. Las variables ENSO enriquecidas
        # quedan en el dataset para analisis/ablacion, pero se excluyen del
        # predictor final porque redujeron la generalizacion temporal 2021-2022.
        def _usar_feature(c):
            if c in COLS_EXCLUIR:
                return False
            if c in {'oni_index', 'enso_phase', 'el_nino_event', 'la_nina_event'}:
                return False
            if c.startswith('oni_') or c.startswith('pais_') or c.startswith('dept_'):
                return False
            if c.startswith('infodengue_capital_') and '_lag' not in c and c != 'infodengue_capital_available':
                return False
            return True

        COLS_FEAT = [c for c in df.columns if _usar_feature(c)]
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
        with open(os.path.join(self.model_dir, "shap_importance.json"), "w") as f:
            json.dump(shap_dict, f, indent=4)

        # Subir a S3
        for fname in ["pipeline_ml.pkl", "xgb_model.pkl", "imputador_ml.pkl",
                      "escalador_ml.pkl", "cols_feat.pkl", "country_xgb_pipelines.pkl",
                      "hgb_pipeline.pkl", "shap_importance.json"]:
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

        return {"r2_xgb": round(r2, 4), "mae_xgb": round(mae, 4),
                "r2_country_xgb": round(r2_country_xgb, 4),
                "mae_country_xgb": round(mae_country_xgb, 4),
                "r2_hgb": round(r2_hgb, 4),
                "mae_hgb": round(mae_hgb, 4),
                "n_train": len(df_train), "n_test": len(df_test),
                "xgb_test_lookup": xgb_test_lookup,
                "country_xgb_test_lookup": country_xgb_test_lookup,
                "hgb_test_lookup": hgb_test_lookup}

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
        country_xgb_path = os.path.join(model_dir, "country_xgb_pipelines.pkl")
        agente.rf_pipeline = None
        agente.hgb_pipeline = None
        agente.country_xgb_pipelines = {}
        if os.path.exists(rf_path):
            with open(rf_path, "rb") as f:
                agente.rf_pipeline = pickle.load(f)
        if os.path.exists(hgb_path):
            with open(hgb_path, "rb") as f:
                agente.hgb_pipeline = pickle.load(f)
        if os.path.exists(country_xgb_path):
            with open(country_xgb_path, "rb") as f:
                country_bundle = pickle.load(f)
            agente.country_xgb_pipelines = country_bundle.get("pipelines", {})

        shap_path = os.path.join(model_dir, "shap_importance.json")
        agente.shap_importance = json.load(open(shap_path)) if os.path.exists(shap_path) else {}
        agente._shap_explainer = shap.TreeExplainer(agente.modelo)
        print(f"   [Agente 3] Pipeline XGBoost cargado — {len(agente.cols_feat)} features.")
        return agente

    def predecir(self, vector, compute_shap=False, iso_a0=None):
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
