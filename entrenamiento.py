import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import os

def entrenar_modelos():
    if not os.path.exists("train_clima.csv") or not os.path.exists("test_clima.csv"):
        print("❌ Error: No se encontraron los archivos de entrenamiento/prueba.")
        return

    print("📊 Cargando datos preprocesados...")
    train = pd.read_csv("train_clima.csv")
    test = pd.read_csv("test_clima.csv")

    # Separar características (X) y la variable a predecir (y)
    # IMPORTANTE: Quitamos 'PRECIPITACION' para no hacer trampa (data leakage)
    columnas_a_quitar = ['lluvia_binaria', 'PRECIPITACION', 'ESTADO', 'FECHA'] 
    features = [col for col in train.columns if col not in columnas_a_quitar and train[col].dtype in ['float64', 'int64', 'int32']]

    X_train, y_train = train[features], train['lluvia_binaria']
    X_test, y_test = test[features], test['lluvia_binaria']

    print(f"🧠 Entrenando con {len(features)} variables: {features}")

    # Inicializar Modelos
    modelos = {
        'Regresión Logística': LogisticRegression(max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    resultados = {}

    # Entrenar y Evaluar
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (nombre, modelo) in enumerate(modelos.items()):
        print(f"⚙️ Entrenando {nombre}...")
        modelo.fit(X_train, y_train)
        predicciones = modelo.predict(X_test)
        probabilidades = modelo.predict_proba(X_test)[:, 1]

        # Métricas
        acc = accuracy_score(y_test, predicciones)
        f1 = f1_score(y_test, predicciones)
        auc = roc_auc_score(y_test, probabilidades)
        resultados[nombre] = {'Accuracy': acc, 'F1-Score': f1, 'AUC-ROC': auc}

        # Matriz de Confusión
        cm = confusion_matrix(y_test, predicciones)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'{nombre}')
        axes[i].set_xlabel('Predicción')
        axes[i].set_ylabel('Realidad')

    plt.tight_layout()
    plt.savefig('matrices_confusion.png')
    print("✅ Gráfica 'matrices_confusion.png' guardada.")

    # Comparativa F1-Score (Gráfico de barras)
    plt.figure(figsize=(8, 5))
    nombres_modelos = list(resultados.keys())
    f1_scores = [resultados[m]['F1-Score'] for m in nombres_modelos]
    
    sns.barplot(x=nombres_modelos, y=f1_scores, palette='viridis')
    plt.title('Comparativa de Modelos (Métrica F1-Score)')
    plt.ylabel('F1-Score (Más alto es mejor)')
    plt.ylim(0, 1)
    for i, v in enumerate(f1_scores):
        plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
    
    plt.savefig('comparativa_f1.png')
    print("✅ Gráfica 'comparativa_f1.png' guardada.")

    print("-" * 50)
    print("🏆 RESULTADOS FINALES 🏆")
    for m, res in resultados.items():
        print(f"{m}: Accuracy={res['Accuracy']:.2f} | F1={res['F1-Score']:.2f} | AUC={res['AUC-ROC']:.2f}")
    print("-" * 50)

if __name__ == "__main__":
    entrenar_modelos()