# Prediccion-Lluvia-Mexico-ML
Evaluación predictiva de precipitación en México usando Machine Learning con datos de clima, radiación y contaminantes.
# Evaluación Predictiva de Precipitaciones en México 🌧️🇲🇽

Autor: Durán Hernández Josué David

Descripción del Proyecto
Este proyecto de Machine Learning busca predecir la ocurrencia de lluvia a nivel nacional en México. En lugar de utilizar únicamente el clima tradicional, el modelo integra datos de emisiones contaminantes (SEMARNAT), radiación solar (CeMIE-Sol) y climatología (CONAGUA) para analizar cómo interactúan estos factores en la formación de precipitaciones.

Estructura de los Archivos 📂
`preprocesamiento.py`: Binarización de datos, feature engineering (lags, promedios) y partición temporal (Train: hasta 2019, Test: 2020+).
`analisis.py`: Exploración de datos (EDA) y generación de la matriz de correlación lineal.
`entrenamiento.py`: Entrenamiento y evaluación de Regresión Logística, Random Forest y XGBoost.
`importancia.py`: Extracción de "Feature Importance" usando el modelo ganador (XGBoost).
`modelo_lstm.py`: Arquitectura de Deep Learning (Red Neuronal) para validación de secuencias temporales.
`train_clima.csv` / `test_clima.csv`: Datasets preprocesados y listos para los modelos.

Resultados Destacados 🏆
   Modelo Ganador:** XGBoost logró un F1-Score de **0.98** y un AUC-ROC de **0.90**.
   Insight Principal:** A través del análisis de *Feature Importance*, la Inteligencia Artificial determinó que las emisiones de **Óxidos de             Nitrógeno (NOx) tienen un poder predictivo significativamente mayor sobre las precipitaciones en México que las partículas PM10 o la radiación        solar.
