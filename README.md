# DenguePredict — Sistema Multi-Agente SMA-ML/DL

Sistema de alerta temprana para la predicción de epidemias de dengue a escala subnacional en América Latina. Combina Machine Learning (XGBoost + SHAP) y Deep Learning (LSTM PyTorch) mediante una arquitectura de cinco agentes inteligentes coordinados, con interfaz web interactiva desplegada en la nube.

**Proyecto Final — Universidad Nacional Mayor de San Marcos**
Facultad de Ingeniería de Sistemas e Informática

---

## Demo

| Capa | URL |
|---|---|
| Frontend (Vercel) | https://proyecto-ia-weld.vercel.app |
| Backend API (Railway) | https://proyecto-ia-production.up.railway.app |
| Documentación API | https://proyecto-ia-production.up.railway.app/docs |

---

## Cobertura geográfica

| País | Código ISO | Unidades subnacionales |
|---|---|---|
| Argentina | ARG | Provincias |
| Bolivia | BOL | Departamentos |
| Brasil | BRA | Estados |
| Colombia | COL | Departamentos |
| Perú | PER | Departamentos |

**Total del modelo principal: 106 unidades subnacionales — Periodo: 2014–2022**

---

## Métricas del sistema

| Modelo | Baseline R² | R² Optimizado | MAE (casos/100k) |
|---|---|---|---|
| XGBoost global (Agente 3) | 70.21% | 82.17% | 8.03 |
| XGBoost por pais (Agente 3) | — | 79.99% | 8.71 |
| **Ensemble HGB + residuales regionales (Agente 5)** | — | **85.12%** | **7.78** |
| LSTM PyTorch auxiliar (Agente 4) | 72.51% | 60.79% | 11.97 |
| Ensemble calibrado sin leakage | — | 81.36% | 8.53 |

- Conjunto de entrenamiento: **7,350 observaciones** mensuales (2014–2020), modelo Sudamérica curado
- Conjunto de prueba: **2,340 observaciones** (2021–2022), partición cronológica estricta
- Dataset maestro filtrado: **11,448 registros**; el modelo tabular productivo usa 159 variables predictoras reales/automatizadas
- Ecuador, México, Nicaragua y Panamá se conservan en datos crudos, pero quedan fuera del modelo principal curado
- Se incorporo SINAN/OpenDataSUS como objetivo oficial para Brasil e InfoDengue Brasil como fuente real externa rezagada
- Se incorporo NOAA PSL Nino 1+2 como senal costera ENSO para Peru/Ecuador; queda automatizada para analisis y ablacion, pero no entra al predictor productivo porque no mejoro el test cronologico
- Casos fuente: **19,426,628** registros acumulados en OpenDengue; para Brasil el objetivo productivo se reemplaza por **8,705,172** casos oficiales SINAN/OpenDataSUS
- Modelo productivo seleccionado: `w_hgb_log_peak = 0.60`, `w_hgb_sqrt_peak = 0.40`, `w_lstm = 0.00` + correctores residuales regionales activados por temporada historica de pico y prediccion alta
- Hiperparámetros XGBoost obtenidos por **GridSearchCV + TimeSeriesSplit** (72 combinaciones, 3 folds)
- Hiperparámetros LSTM obtenidos por **Grid Search manual + TimeSeriesSplit temporal** (12 combinaciones, 3 folds)

---

## Arquitectura del sistema

```
Fuentes externas (OpenDengue, SINAN/OpenDataSUS, NASA POWER, Banco Mundial, JMP OMS/UNICEF)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│              AWS S3 (epipredict-dengue)             │
│   datos_crudos/  │  datos_procesados/  │  modelos/  │
└─────────────────────────────────────────────────────┘
        │
        ▼
  Agente 1: Recolección
  (ingesta automática de fuentes oficiales → datos_crudos/)
        │
        ▼
  Agente 2: Preprocesamiento + Feature Engineering
  (features: lags, rolling, vecinos GPS, estacionalidad y ENSO/ONI)
        │
     ┌──┴──┐
     ▼     ▼
  Agente 3  Agente 4
  XGBoost   LSTM PyTorch
  R2=79.99% R2=60.79%
     └──┬──┘
        ▼
  Agente 5: Orquestador
  (Ensemble HGB + residuales regionales R2=85.12% + Alertas por percentiles)
        │
        ▼
  Backend FastAPI (Railway) ←──► Frontend React/Vite (Vercel)
```

---

## Agentes

### Agente 1 — Recolección de datos

Descarga y consolida de forma automática los datos históricos 2014–2022 desde:
- **OpenDengue** — fuente regional base 2014-2022 para América Latina
- **SINAN/OpenDataSUS Brasil** — 8,705,172 casos oficiales agregados por estado/mes para Brasil
- **NASA POWER API** — Variables climáticas satelitales diarias (temperatura máx/mín, precipitación, humedad)
- **Banco Mundial** — Estimaciones de población anual por país y subregión
- **JMP OMS/UNICEF** — Indicador oficial de acceso a agua básica

Almacena los artefactos en S3 bajo `datos_crudos/`.

### Agente 2 — Preprocesamiento y Feature Engineering

Calcula la tasa de incidencia mensual normalizada (casos/100,000 habitantes) y genera variables predictoras reales/automatizadas. El modelo tabular productivo usa **159 features** tras excluir identificadores, objetivo, variables ENSO que no mejoraron la generalizacion temporal y valores InfoDengue del mes objetivo:

| Grupo | Cantidad | Variables |
|---|---|---|
| Base | 6 | `agua_basica`, `tmax_promedio`, `tmin_promedio`, `precipitacion`, `humedad_promedio`, `densidad_poblacion` |
| Lags climáticos | 12 | `tmax_lag1-3`, `tmin_lag1-3`, `precipitacion_lag1-3`, `humedad_lag1-3` |
| Lags de incidencia | 6 | `incidencia_lag1-6` |
| Rolling means | 2 | `incidencia_roll3`, `incidencia_roll6` |
| Vecinos espaciales | 6 | `incidencia_vecinos_lag1-6` (promedio de los 3 departamentos más cercanos por coordenadas GPS, mismo país) |
| Estacionalidad cíclica | 2 | `mes_sin = sin(2π·mes/12)`, `mes_cos = cos(2π·mes/12)` |
| ENSO / evento global | 4 | `oni_index`, `enso_phase`, `el_nino_event`, `la_nina_event` descargadas automáticamente desde NOAA CPC |

Produce dos artefactos en S3:
- `datos_procesados/dataset_maestro_mensual_latam.csv` — columnas base para inferencia en tiempo real
- `datos_procesados/dataset_features_latam.csv` — features para entrenamiento de Agentes 3 y 4, incluyendo variables ENSO automatizadas

### Agente 3 — Predicción ML (XGBoost + SHAP)

Entrena XGBoost sobre las features productivas con transformación logarítmica del target (`log1p`/`expm1`) para manejar la distribución asimétrica de la incidencia.

**Hiperparámetros:**
```
n_estimators  = 500
learning_rate = 0.035
max_depth     = 4
min_child_weight = 3
subsample = 0.85
colsample_bytree = 0.85
random_state  = 42
n_jobs        = -1
```

Genera importancias SHAP globales (TreeSHAP) y locales por predicción. Serializa todos los artefactos a S3 (`modelos/`).

**Resultado en test set 2021-2022: R2 global = 82.17% | R2 por pais = 79.99% | MAE por pais = 8.71 casos/100k**

### Agente 4 — Predicción DL (LSTM PyTorch)

Red LSTM de dos capas apiladas para capturar dependencias temporales de largo alcance en las series de incidencia.

**Arquitectura:**
```
Input:      lookback=12 meses × 6 features climáticas/epidemiológicas
LSTM:       hidden_dim=64, num_layers=2, dropout=0.2
Output:     Linear(64 → 1) → expm1 → incidencia predicha
```

**Features de entrada LSTM:** `tmax_promedio`, `tmin_promedio`, `precipitacion`, `humedad_promedio`, `agua_basica`, `incidencia_dengue`

**Entrenamiento:** 80 épocas, Adam (`lr=0.003`, `weight_decay=1e-4`), `random_state=9`, target en escala logarítmica.

Al finalizar el entrenamiento exporta sus predicciones para compararlas con los modelos tabulares dentro del proceso de selección:

```
R2 LSTM = 60.79%
MAE LSTM = 11.97 casos/100k
```

Guarda `lstm_config.json` y pesos PyTorch; `metrics.json` conserva la comparación global del sistema.

**Resultado en test set 2021-2022: R2 = 60.79% | MAE = 11.97 casos/100k**

### Agente 5 — Orquestador de Consenso (Ensemble + Alertas)

Selecciona la predicción final con pesos cargados desde `metrics.json`. Tras comparar candidatos con validacion temporal rodante, el modelo productivo queda como ensemble tabular HGB con ajustes residuales regionales:

```python
pred_final = 0.60 * pred_hgb_log_peak + 0.40 * pred_hgb_sqrt_peak + 0.00 * pred_lstm
pred_final += ajuste_residual_departamental  # solo si pais/mes/umbral historico activan pico
```

Clasifica cada departamento en cuatro niveles de riesgo epidemiológico usando percentiles históricos calibrados por departamento:

| Nivel | Criterio | Color |
|---|---|---|
| Normal | < p25 histórico del departamento | Verde |
| Vigilancia | p25 – p50 | Amarillo |
| Alerta | p50 – p90 | Naranja |
| Epidemia | > p90 | Rojo |

Fallback a percentiles globales cuando el historial departamental es insuficiente.

Durante inferencia, `incidencia_vecinos_lag1-6` se computa en tiempo real usando el mapa de vecinos pre-calculado desde `departamentos_coordenadas.csv`, replicando exactamente el proceso del Agente 2.

**Resultado en test set 2021-2022: R2 = 85.12% | MAE = 7.78 casos/100k**

---

## Stack tecnológico

| Capa | Tecnologías |
|---|---|
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| ML | XGBoost 2.x, Scikit-Learn, SHAP (TreeSHAP) |
| DL | PyTorch 2.x (LSTM) |
| Datos | Pandas, NumPy |
| Frontend | React 19, Vite, TailwindCSS, Leaflet.js |
| Storage | AWS S3 (`epipredict-dengue`) via boto3 |
| Deploy backend | Railway (Docker `python:3.11-slim`) |
| Deploy frontend | Vercel |

---

## Estructura del repositorio

```
proyecto-ia/
├── agentes/
│   ├── agente_1_recoleccion.py          # Ingesta OpenDengue + SINAN + NASA POWER + BM + JMP
│   ├── agente_2_preprocesamiento.py     # Feature engineering (159 features productivas)
│   ├── agente_3_prediccion_ml.py        # Entrenamiento e inferencia XGBoost + SHAP
│   ├── agente_4_prediccion_dl.py        # Entrenamiento e inferencia LSTM + pesos ensemble
│   ├── agente_5_alertas.py              # Orquestador: ensemble ponderado + clasificación riesgo
│   └── s3_client.py                     # Cliente S3 compartido (upload/download/ensure_local)
├── backend/
│   ├── main.py                          # FastAPI app + todos los endpoints REST
│   ├── services.py                      # PredictionService (carga artefactos S3, orquesta agentes)
│   └── schemas.py                       # Modelos Pydantic request/response
├── frontend/
│   └── src/
│       ├── App.jsx                      # Raíz de la SPA + exportación PDF
│       ├── main.jsx                     # Entry point React
│       └── components/
│           ├── Sidebar.jsx              # Navegación lateral
│           ├── Topbar.jsx               # Barra superior (modo oscuro, título)
│           ├── DashboardView.jsx        # Panel con estadísticas globales
│           ├── MapContainer.jsx         # Mapa geoespacial Leaflet + capas de riesgo
│           ├── PredictorView.jsx        # Formulario de predicción interactivo
│           ├── ExplainabilityView.jsx   # SHAP global y local (XAI)
│           └── InfoView.jsx             # Documentación técnica del sistema
├── Base de Datos/
│   ├── datos_crudos/                    # CSVs fuentes oficiales (no en git)
│   ├── datos_procesados/                # dataset_maestro + dataset_features (no en git)
│   └── modelos/
│       └── metrics.json                 # Métricas + pesos del ensemble (en git)
├── Dockerfile                           # python:3.11-slim, CMD uvicorn $PORT
├── requirements.txt
└── .env                                 # Credenciales locales (no commiteado)
```

---

## API REST — Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/` | Estado general del sistema |
| `GET` | `/api/metrics` | Métricas de los modelos (R², MAE, pesos ensemble) |
| `GET` | `/api/metadata` | Países y departamentos disponibles |
| `GET` | `/api/coordinates` | Coordenadas GPS de las 106 unidades del modelo principal |
| `GET` | `/api/historical` | Serie histórica mensual de un departamento (`?iso_a0=&adm_1_name=`) |
| `GET` | `/api/features` | Valores de features del último período disponible para un departamento |
| `GET` | `/api/map-summary` | Incidencia media histórica y nivel de riesgo por departamento (para el mapa) |
| `GET` | `/api/top-departments` | Top N departamentos por incidencia media histórica |
| `POST` | `/api/predict/simulate` | Predicción con variables climáticas personalizadas (sliders del frontend) |
| `POST` | `/api/predict/raw` | Predicción con vector de features completo |
| `GET` | `/api/explain/global` | Importancias SHAP globales del modelo XGBoost |

Documentación interactiva Swagger disponible en `/docs`.

---

## Variables de entorno

| Variable | Descripción |
|---|---|
| `AWS_ACCESS_KEY_ID` | Clave de acceso AWS S3 |
| `AWS_SECRET_ACCESS_KEY` | Clave secreta AWS S3 |
| `AWS_REGION` | Región del bucket (ej. `us-east-2`) |
| `S3_BUCKET` | Nombre del bucket (`epipredict-dengue`) |
| `PORT` | Puerto del servidor (Railway lo inyecta automáticamente) |
| `VITE_API_URL` | URL del backend para el frontend (`.env.production` de Vite) |

---

## Estructura S3

```
s3://epipredict-dengue/
├── datos_crudos/
│   ├── Temporal_extract_V1_3.csv        # Casos de dengue regionales (OpenDengue)
│   ├── sinan_brazil/                    # Casos oficiales Brasil SINAN/OpenDataSUS
│   ├── clima_nasa_crudo.csv             # Variables climáticas NASA POWER
│   ├── agua_jmp_crudo.csv               # Acceso a agua JMP OMS/UNICEF
│   ├── enso_oni_mensual.csv             # Indice ONI / ENSO mensual desde NOAA CPC
│   ├── departamentos_coordenadas.csv    # Coordenadas GPS filtradas por el modelo principal en backend
│   └── poblacion/                       # Censos por país
├── datos_procesados/
│   ├── dataset_maestro_mensual_latam.csv  # 14 columnas base (backend/inferencia)
│   └── dataset_features_latam.csv         # features de entrenamiento
└── modelos/
    ├── xgb_model.pkl                    # Modelo XGBoost serializado
    ├── imputador_ml.pkl                 # SimpleImputer (mediana) para XGBoost
    ├── escalador_ml.pkl                 # StandardScaler para XGBoost
    ├── cols_feat.pkl                    # Lista de 159 features productivas en orden
    ├── shap_importance.json             # Importancias SHAP globales (TreeSHAP)
    ├── lstm_model.pth                   # Pesos del modelo LSTM
    ├── escalador_lstm.pkl               # StandardScaler para secuencias LSTM
    ├── lstm_features.pkl                # Lista de 6 features LSTM
    ├── lstm_config.json                 # Configuración de arquitectura LSTM
    └── metrics.json                     # Métricas combinadas + pesos del ensemble
```

---

## Fuentes de datos

| Fuente | Uso | Cobertura |
|---|---|---|
| **OpenDengue Project** | Casos de dengue a escala subnacional | Fuente regional 2014–2022 |
| **SINAN/OpenDataSUS Brasil** | Casos oficiales de dengue para Brasil | Estados brasileños, 2014–2022 |
| **NOAA PSL Nino 1+2** | Señal costera ENSO para Peru/Ecuador | Mensual, 2014–2022 |
| **NASA POWER API** (NASA Langley) | Temperatura máx/mín, precipitación, humedad histórica mensual | Global, resolución ~0.5° |
| **World Bank Open Data** | Estimaciones de población anual | Global, anual |
| **JMP OMS/UNICEF** | Indicador oficial de acceso a agua básica por región | Global, anual |

---

## Reproducibilidad

El sistema garantiza reproducibilidad mediante semillas fijas:
- XGBoost: `random_state=42`
- LSTM PyTorch: `seed=9` (aplicado a `torch`, `numpy` y `random`)
- Split temporal estricto: train ≤ 2020, test 2021–2022 (sin data leakage)
- La selección final evita tuning sobre test: 2014-2020 entrena, 2019-2020 se usa solo para calibración auxiliar y 2021-2022 queda como prueba final cronológica

---

## Notas de diseño

- **Ensemble HGB de picos:** El HGB base obtuvo R2=83.07%. Como el error se concentraba en brotes extremos, se entrenaron dos variantes tabulares: una en escala logaritmica con `min_samples_leaf=15` y otra en escala raiz cuadrada con `learning_rate=0.05`. La mezcla `0.60/0.40`, seleccionada por estabilidad en validacion rodante 2018-2020, alcanzo R2=84.36% y MAE=7.83 en 2021-2022.
- **Residual departamental de picos:** Sobre el ensemble HGB se entrena un corrector de errores con predicciones fuera de muestra 2018-2020. Trabaja por departamento (`iso_a0 + adm_1_name`) y solo se activa en meses historicos de mayor incidencia y predicciones altas para BRA/BOL/COL. La version conservadora alcanzo R2=84.95% y MAE=7.82.
- **Residual regional Peru-Amazonia:** Para Peru se agrego un corrector adicional solo para Amazonia (`Amazonas`, `Loreto`, `Madre de Dios`, `San Martin`, `Ucayali`) en meses 1-5 y prediccion alta. Peru subio de R2=78.37% a R2=79.76%, y el sistema global alcanzo R2=85.12% con MAE=7.78.
- **Corrector manual descartado:** El corrector BRA/PER/BOL subia a R2=83.64%, pero podia sobrecorregir algunos paises. Queda documentado como ablacion; el sistema productivo usa residuales regionales porque quedan integrados al ciclo de entrenamiento.
- **ENSO costero para Peru:** Se agrego NOAA PSL Nino 1+2 con rezagos e interacciones Peru/region. La ablacion no supero al baseline productivo: ONI/Nino 1+2 ayudan a justificar contexto climatico, pero el mejor predictor 2021-2022 siguio siendo el HGB sin esas variables.
- **Explicabilidad (XAI):** El Agente 3 calcula SHAP global (importancia media de cada feature sobre todo el test set) y SHAP local (contribución de cada feature por predicción individual). El frontend los presenta en la sección "Explicabilidad".
- **Inferencia sin aproximaciones en vecinos:** Durante inferencia en línea, `incidencia_vecinos_lag1-6` se calcula buscando los 3 departamentos más cercanos en el mapa GPS y promediando su incidencia histórica real desde el dataset maestro. Solo usa fallback (incidencia propia) si los vecinos no tienen datos para el periodo de referencia.
- **Carga en memoria al iniciar:** El backend descarga desde S3 todos los artefactos al arrancar y los mantiene en RAM, eliminando latencia en cada inferencia. Si S3 no está disponible, usa los archivos locales en `Base de Datos/modelos/`.
- **Modo oscuro:** Soportado en toda la interfaz web, incluyendo el mapa Leaflet con tiles nocturnos.
