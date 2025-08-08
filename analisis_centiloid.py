import pandas as pd

# Cargar el archivo CSV
archivo = 'centiloid_emparejado_solo_ids_comunes.csv'
df = pd.read_csv(archivo)

col_centiloid = 'Centiloid_fBP_TOT_CORTMEAN'
col_clase = 'dx1'

# Conteo de valores vacíos y no vacíos
total = len(df)
vacios = df[col_centiloid].isna().sum()
no_vacios = total - vacios

# Estadísticas generales
describe = df[col_centiloid].describe()

# Estadísticas por clase dx1
stats_por_clase = df.groupby(col_clase)[col_centiloid].describe()


bitacora = 'BITACORA_CENTILOID.txt'
with open(bitacora, 'a') as f:
    f.write('\n--- Estadísticas generales de Centiloid_fBP_TOT_CORTMEAN ---\n')
    f.write(describe.to_string())
    f.write(f'\nTotal de filas: {total}\n')
    f.write(f'Valores vacíos: {vacios}\n')
    f.write(f'Valores no vacíos: {no_vacios}\n')
    f.write('\n--- Estadísticas por clase dx1 ---\n')
    f.write(stats_por_clase.to_string())
    f.write('\n')

print('--- Estadísticas generales de Centiloid_fBP_TOT_CORTMEAN ---')
print(describe)
print(f'\nTotal de filas: {total}')
print(f'Valores vacíos: {vacios}')
print(f'Valores no vacíos: {no_vacios}')
print('\n--- Estadísticas por clase dx1 ---')
print(stats_por_clase)
