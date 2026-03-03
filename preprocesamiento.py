import pandas as pd
import numpy as np
import os

archivo_origen = "dataset_maestro_evaluacion.csv"

def preprocesar_datos():
    if not os.path.exists(archivo_origen):
        print(f"❌ Error: No se encuentra {archivo_origen}")
        return

    print("⚙️ Iniciando preprocesamiento de datos...")
    df = pd.read_csv(archivo_origen)

    # 1. Binarizar la variable objetivo (Precipitación > 0 = 1, sino 0)
    print("🌧️ Binarizando la lluvia (1 = Llovió, 0 = No llovió)...")
    df['lluvia_binaria'] = (df['PRECIPITACION'] > 0).astype(int)

    # 2. Feature Engineering (Ingeniería de Características)
    print("🧠 Creando nuevas variables (Feature Engineering)...")
    # Buscamos la columna de Estado (puede llamarse ESTADO, Estado, state)
    col_estado = next((col for col in df.columns if col.upper() == 'ESTADO'), None)
    
    if col_estado:
        # Lag temporal agrupado por estado
        df['radiacion_lag1'] = df.groupby(col_estado)['UVA_promedio_mensual'].shift(1)
        df['pm_media_estado'] = df.groupby(col_estado)['Emisiones_PM10'].transform('mean')
    else:
        # Si no hay columna de estado clara, se hace el cálculo general
        df['radiacion_lag1'] = df['UVA_promedio_mensual'].shift(1)
        df['pm_media_estado'] = df['Emisiones_PM10'].mean()

    # Rellenamos los huecos (NaN) que deja el "shift" con ceros para no romper el modelo
    df.fillna(0, inplace=True)

    # 3. Split Temporal (Train <= 2019, Test >= 2020)
    print("✂️ Dividiendo datos en Entrenamiento (Train) y Prueba (Test)...")
    
    # Buscamos la columna de fecha o año
    col_fecha = next((col for col in df.columns if 'FECHA' in col.upper() or 'DATE' in col.upper()), None)
    col_ano = next((col for col in df.columns if 'AÑO' in col.upper() or 'YEAR' in col.upper() or 'ANO' in col.upper()), None)

    if col_fecha and not col_ano:
        df['AÑO_calculado'] = pd.to_datetime(df[col_fecha]).dt.year
        col_ano = 'AÑO_calculado'

    if col_ano:
        train_data = df[df[col_ano] <= 2019]
        test_data = df[df[col_ano] >= 2020]
    else:
        print("⚠️ No se detectó columna de Año explícita. Dividiendo 80% Train y 20% Test chronológicamente...")
        limite = int(len(df) * 0.8)
        train_data = df.iloc[:limite]
        test_data = df.iloc[limite:]

    # 4. Guardar los datasets listos para los modelos
    train_data.to_csv("train_clima.csv", index=False)
    test_data.to_csv("test_clima.csv", index=False)
    
    print("-" * 50)
    print("✅ ¡PREPROCESAMIENTO COMPLETADO!")
    print(f"📊 Datos de Entrenamiento (Train): {len(train_data)} filas.")
    print(f"🧪 Datos de Prueba (Test): {len(test_data)} filas.")
    print("👉 Se crearon los archivos 'train_clima.csv' y 'test_clima.csv'.")
    print("-" * 50)

if __name__ == "__main__":
    preprocesar_datos()