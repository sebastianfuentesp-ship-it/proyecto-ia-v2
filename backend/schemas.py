# -*- coding: utf-8 -*-
"""
SMA-ML/DL - Backend Schemas
---------------------------
Modelos de validación Pydantic para peticiones y respuestas HTTP.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class ClimaOverrides(BaseModel):
    tmax_promedio: Optional[float] = Field(None, description="Temperatura Máxima promedio en °C")
    tmin_promedio: Optional[float] = Field(None, description="Temperatura Mínima promedio en °C")
    precipitacion: Optional[float] = Field(None, description="Precipitación acumulada en mm")
    humedad_promedio: Optional[float] = Field(None, description="Humedad Relativa promedio en %")

class SimulationRequest(BaseModel):
    iso_a0: str = Field(..., example="PER", description="Código ISO del país (3 letras)")
    adm_1_name: str = Field(..., example="LORETO", description="Nombre del departamento/subregión")
    ano: Optional[int] = Field(None, example=2022, description="Año de referencia (opcional; si se omite usa el último registro disponible)")
    mes: Optional[int] = Field(None, example=6, description="Mes de referencia (1-12, opcional)")
    clima_overrides: Optional[Dict[str, float]] = Field(None, description="Valores simulados por el usuario para cualquier variable")
    include_shap: bool = Field(False, description="Si True, calcula y retorna valores SHAP locales (más lento)")

class RawPredictionRequest(BaseModel):
    features: List[float] = Field(..., description="Vector de 23 características ordenadas")

class RiskLevel(BaseModel):
    nivel: str = Field(..., description="Descripción del riesgo: Normal, Vigilancia, Alerta, Epidemia")
    codigo: str = Field(..., description="Etiqueta corta del riesgo")
    color: str = Field(..., description="Color hexadecimal para renderizado en frontend")

class PredictionResponse(BaseModel):
    prediccion_ml: float = Field(..., description="Predicción del Agente ML (XGBoost)")
    riesgo_ml: RiskLevel = Field(..., description="Nivel de riesgo estimado por XGBoost")
    prediccion_lstm: Optional[float] = Field(None, description="Predicción del Agente LSTM (PyTorch LSTM secuencial)")
    riesgo_lstm: Optional[RiskLevel] = Field(None, description="Nivel de riesgo estimado por el LSTM")
    prediccion_country_xgb: Optional[float] = Field(None, description="Prediccion XGBoost especializada por pais")
    prediccion_rf: Optional[float] = Field(None, description="Prediccion Random Forest auxiliar")
    prediccion_hgb: Optional[float] = Field(None, description="Prediccion HistGradientBoosting auxiliar")
    prediccion_hgb_log_peak: Optional[float] = Field(None, description="Prediccion HGB log optimizada para picos")
    prediccion_hgb_sqrt_peak: Optional[float] = Field(None, description="Prediccion HGB raiz optimizada para picos")
    correccion_residual_peak: Optional[float] = Field(None, description="Ajuste residual departamental para picos epidemicos")
    correccion_residual_peru: Optional[float] = Field(None, description="Ajuste residual regional especializado para Peru")
    prediccion_ensemble: float = Field(..., description="Prediccion final del ensemble ponderado")
    riesgo_ensemble: RiskLevel = Field(..., description="Nivel de riesgo de la predicción final del Ensemble")
    features_usadas: Optional[Dict[str, float]] = Field(None, description="Características utilizadas como entrada al modelo")
    percentiles_locales: Optional[Dict[str, float]] = Field(None, description="Percentiles locales de incidencia (p25, p50, p90)")
    shap_local: Optional[Dict[str, float]] = Field(None, description="Valores SHAP locales por feature para esta predicción específica")

class HistoricalRecord(BaseModel):
    fecha: str
    ano: int
    mes: int
    casos: int
    incidencia: float
    tmax: float
    tmin: float
    precipitacion: float
    humedad: float

class CountryMetadata(BaseModel):
    iso_a0: str
    departamentos: List[str]
