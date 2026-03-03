import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
import os

def graficar_importancia():
    print("📊 Cargando datos para analizar la mente de XGBoost...")
    train = pd.read_csv("train_clima.csv")

    columnas_a_quitar = ['lluvia_binaria', 'PRECIPITACION', 'ESTADO', 'FECHA'] 
    features = [col for col in train.columns if col not in columnas_a_quitar and train[col].dtype in ['float64', 'int64', 'int32']]

    X_train, y_train = train[features], train['lluvia_binaria']

    # Entrenamos a tu modelo ganador
    modelo_xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    modelo_xgb.fit(X_train, y_train)

    # Extraemos la importancia
    importancias = modelo_xgb.feature_importances_
    
    # Creamos un DataFrame para ordenarlas fácilmente
    df_importancia = pd.DataFrame({'Variable': features, 'Importancia': importancias})
    df_importancia = df_importancia.sort_values(by='Importancia', ascending=False)

    # Graficamos
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importancia', y='Variable', data=df_importancia, palette='magma')
    plt.title('Feature Importance: ¿Qué variables predicen mejor la lluvia? (XGBoost)')
    plt.xlabel('Nivel de Importancia en el Modelo')
    plt.ylabel('Variables Meteorológicas y Contaminantes')
    plt.tight_layout()

    plt.savefig('feature_importance.png')
    print("✅ ¡Listo! Abre el archivo 'feature_importance.png' para ver los resultados.")

if __name__ == "__main__":
    graficar_importancia()