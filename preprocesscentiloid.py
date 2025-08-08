import pandas as pd
import os

# Ruta al archivo de Centiloid
centiloid_path = '/home/armada/Documents/scans/Centiloid-Amyloid_Centiloid_Values/resources/csv/files/OASIS3_amyloid_centiloid.csv'
# Ruta al archivo principal de IDs organizados
ids_path = '/home/armada/Documents/Multimodaldataset/match_mri_cdr_unicos_20250603.csv'
# Ruta para guardar el archivo procesado
output_path = '/home/armada/Documents/Multimodaldataset/centiloid_emparejado.csv'
# Ruta de la bitácora
bitacora_path = '/home/armada/Documents/Multimodaldataset/BITACORA_CENTILOID.txt'

# Leer archivos
if not os.path.exists(centiloid_path):
    raise FileNotFoundError(f'No se encontró el archivo: {centiloid_path}')
if not os.path.exists(ids_path):
    raise FileNotFoundError(f'No se encontró el archivo: {ids_path}')

df_centiloid = pd.read_csv(centiloid_path)
df_ids = pd.read_csv(ids_path)

# Bitácora: inicio
with open(bitacora_path, 'w') as f:
    f.write('BITÁCORA DE EMPAREJAMIENTO CENTILOID\n')
    f.write('====================================\n')
    f.write(f'Archivo Centiloid: {centiloid_path}\n')
    f.write(f'Archivo IDs base: {ids_path}\n')
    f.write(f'Total de filas Centiloid: {len(df_centiloid)}\n')
    f.write(f'Total de filas IDs: {len(df_ids)}\n')

# Detectar columna de ID en ambos archivos
id_col_centiloid = 'subject_id'
id_col_ids = [col for col in df_ids.columns if 'OASISID' in col][0]


# Seleccionar solo la columna de interés de Centiloid (ajustar aquí si se requiere otra)
columna_centi = 'Centiloid_fBP_TOT_CORTMEAN'
columnas_relevantes = [id_col_centiloid]
if 'days_to_visit' in df_centiloid.columns:
    columnas_relevantes.append('days_to_visit')
if columna_centi in df_centiloid.columns:
    columnas_relevantes.append(columna_centi)
else:
    raise ValueError(f'No se encontró la columna {columna_centi} en el archivo de Centiloid.')
df_centiloid_filtrado = df_centiloid[columnas_relevantes].copy()

# Si hay duplicados de subject_id, quedarnos solo con el registro de la última visita (mayor days_to_visit)
if 'days_to_visit' in df_centiloid_filtrado.columns:
    df_centiloid_filtrado = df_centiloid_filtrado.sort_values(['subject_id', 'days_to_visit'], ascending=[True, False])
    df_centiloid_filtrado = df_centiloid_filtrado.drop_duplicates(subset=['subject_id'], keep='first')
else:
    # Si no hay days_to_visit, solo quitar duplicados de subject_id conservando el primero
    df_centiloid_filtrado = df_centiloid_filtrado.drop_duplicates(subset=['subject_id'], keep='first')

# Filtrar solo los IDs que existen en ambos archivos (intersección)
ids_centiloid = set(df_centiloid[id_col_centiloid].astype(str))
ids_base = set(df_ids[id_col_ids].astype(str))
ids_comunes = ids_base.intersection(ids_centiloid)


# Filtrar el DataFrame base para dejar solo los IDs que están en Centiloid y eliminar duplicados de ID
mask = df_ids[id_col_ids].astype(str).isin(ids_comunes)
df_filtrado = df_ids[mask].copy()
df_filtrado = df_filtrado.drop_duplicates(subset=[id_col_ids], keep='first')


# Hacer merge solo con los IDs filtrados y únicos
result = pd.merge(df_filtrado, df_centiloid_filtrado, left_on=id_col_ids, right_on=id_col_centiloid, how='left')


# Imputar valores vacíos de Centiloid_fBP_TOT_CORTMEAN usando el promedio de la clase dx1
col_centiloid = 'Centiloid_fBP_TOT_CORTMEAN'
col_clase = 'dx1'
if col_centiloid in result.columns and col_clase in result.columns:
    promedios_por_clase = result.groupby(col_clase)[col_centiloid].mean()
    # Rellenar valores vacíos según el promedio de la clase dx1
    def rellenar_con_promedio(row):
        if pd.isna(row[col_centiloid]):
            valor = promedios_por_clase.get(row[col_clase], result[col_centiloid].mean(skipna=True))
            return round(valor, 4) if not pd.isna(valor) else round(result[col_centiloid].mean(skipna=True), 4)
        else:
            return round(row[col_centiloid], 4)
    result[col_centiloid] = result.apply(rellenar_con_promedio, axis=1)
    # Bitácora: registrar los promedios usados
    with open(bitacora_path, 'a') as f:
        f.write('Imputación: valores vacíos de Centiloid_fBP_TOT_CORTMEAN rellenados con el promedio de la clase dx1 correspondiente.\n')
        f.write('Promedios por clase dx1:\n')
        f.write(promedios_por_clase.to_string())
        f.write('\n')

# Bitácora: después de filtrar y emparejar
with open(bitacora_path, 'a') as f:
    f.write(f'IDs en ambos archivos: {len(ids_comunes)}\n')
    f.write(f'Total de filas tras filtrar y emparejar: {len(result)}\n')
    f.write('Primeras filas del resultado filtrado:\n')
    f.write(result.head().to_string())
    f.write('\n====================================\n')
    f.write('INTERPRETACIÓN EXPERTA SOBRE VALORES NEGATIVOS DE CENTILOID:\n')
    f.write('Los valores negativos en Centiloid indican ausencia de acumulación de beta amiloide.\n')
    f.write('Son válidos y reflejan sujetos amiloide-negativos, especialmente en controles.\n')
    f.write('No deben ser tratados como error, sino como parte del rango normal de la escala.\n')
    f.write('Se recomienda mantenerlos en el análisis y documentar esta interpretación.\n')

# Guardar el archivo filtrado y emparejado
output_filtrado = output_path.replace('.csv', '_solo_ids_comunes.csv')
print(f'Guardando archivo filtrado y emparejado en: {output_filtrado}')
result.to_csv(output_filtrado, index=False)
print(f'Bitácora guardada en: {bitacora_path}')
