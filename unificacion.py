import pandas as pd

# 1. Cargar los archivos 
# Asegúrate de que estén en la misma carpeta que este código en tu VS Code
aire = pd.read_csv("d3_aire01_49_1.csv")
clima = pd.read_csv("data (1).csv")
uva = pd.read_csv("UVA_2015_2024_unidos.csv") # O usa "UVA_2015_2024_unidos (1).csv" si usas el otro

# 2. Función para estandarizar los nombres de los estados y que coincidan a la perfección
def limpiar_estado(s):
    if pd.isna(s): return ''
    s = str(s).strip()
    s = s.replace('Estado de ', '').replace('Estado De ', '').strip()
    if s in ['DF', 'Distrito Federal']: return 'Ciudad de México'
    if 'Veracruz' in s: return 'Veracruz'
    if 'Michoacán' in s: return 'Michoacán'
    if 'Coahuila' in s: return 'Coahuila'
    if 'México' in s and s != 'Ciudad de México': return 'Estado de México'
    return s

print("Limpiando nombres de estados...")
clima['PERIODO'] = pd.to_datetime(clima['PERIODO'], errors='coerce')
clima['ENTIDAD'] = clima['ENTIDAD'].apply(limpiar_estado)

# 3. Preparar Datos de Aire (Contaminantes por Estado)
# Agrupamos por estado y sumamos todas sus emisiones
aire['ENTIDAD'] = aire['Entidad_federativa'].apply(limpiar_estado)
aire_agrupado = aire.groupby('ENTIDAD')[['SO_2', 'CO', 'NOx', 'COV', 'PM_010', 'PM_2_5', 'NH_3']].sum().reset_index()
aire_agrupado.columns = ['ENTIDAD', 'Emisiones_SO2', 'Emisiones_CO', 'Emisiones_NOx', 'Emisiones_COV', 'Emisiones_PM10', 'Emisiones_PM25', 'Emisiones_NH3']

# 4. Preparar Datos de Radiación Solar (UVA)
# Convertimos la fecha y extraemos el mes para que coincida con la tabla de Clima
print("Promediando radiación solar mensual...")
uva['date'] = pd.to_datetime(uva['date'], errors='coerce')
uva['PERIODO'] = uva['date'].dt.to_period('M').dt.to_timestamp()
uva_mensual = uva.groupby('PERIODO')['value'].mean().reset_index()
uva_mensual.rename(columns={'value': 'UVA_promedio_mensual'}, inplace=True)

# 5. FUSIÓN (El Merge)
print("Uniendo todas las bases de datos...")
# Unimos Clima con Emisiones usando el Estado ('ENTIDAD')
df_unido = pd.merge(clima, aire_agrupado, on='ENTIDAD', how='left')

# Unimos el resultado con la Radiación Solar usando la Fecha ('PERIODO')
df_maestro = pd.merge(df_unido, uva_mensual, on='PERIODO', how='left')

# 6. Exportar el Archivo Final
df_maestro.to_csv("dataset_maestro_evaluacion.csv", index=False, encoding='utf-8-sig')

print(f"¡Listo! Archivo guardado con éxito. Filas totales: {df_maestro.shape[0]}, Columnas: {df_maestro.shape[1]}")