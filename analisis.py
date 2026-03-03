import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Configuración del archivo
archivo_datos = "dataset_maestro_evaluacion.csv"

def generar_grafica():
    # Verificar si el archivo maestro existe
    if not os.path.exists(archivo_datos):
        print(f"❌ Error: No se encuentra el archivo '{archivo_datos}' en esta carpeta.")
        return

    print("📊 Procesando datos para el análisis de lluvia...")
    df = pd.read_csv(archivo_datos)

    # 2. Selección de variables para el estudio predictivo
    # Incluimos precipitación, radiación y emisiones contaminantes
    columnas_clave = [
        'PRECIPITACION', 
        'MEDIA', 
        'UVA_promedio_mensual', 
        'Emisiones_PM10', 
        'Emisiones_PM25', 
        'Emisiones_SO2'
    ]
    
    # Eliminamos nulos para asegurar precisión matemática
    df_final = df[columnas_clave].dropna()
    
    print(f"✅ Analizando {len(df_final)} registros unificados.")

    # 3. Cálculo de Correlación
    correlacion = df_final.corr()

    # 4. Crear el Mapa de Calor Profesional
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlacion, annot=True, cmap='coolwarm', center=0, fmt=".2f", linewidths=1)
    
    plt.title('Mapa de Correlación: Factores que influyen en la Precipitación')
    plt.tight_layout()

    # 5. Guardar el resultado como imagen
    nombre_imagen = 'resultado_final_analisis.png'
    plt.savefig(nombre_imagen)
    
    print("-" * 40)
    print(f"¡LOGRADO! El análisis se guardó como: {nombre_imagen}")
    print("Ábrelo desde tu panel de archivos a la izquierda.")
    print("-" * 40)

if __name__ == "__main__":
    generar_grafica()