import pandas as pd
from datetime import datetime

# Cargar el archivo CSV original
input_csv = "/home/rmbk/adnet/Multimodaldataset/match_mri_cdr.csv"

# Leer el archivo CSV
print(f"Leyendo archivo: {input_csv}")
df = pd.read_csv(input_csv)
print(f"Registros originales: {len(df)}")

# Mantener solo un registro por OASISID (el último si hay repetidos)
if 'OASISID' in df.columns:
    df_unicos = df.drop_duplicates('OASISID', keep='last')
    print(f"Registros únicos por OASISID: {len(df_unicos)}")
else:
    print("Columna 'OASISID' no encontrada. No se puede filtrar por ID único.")
    df_unicos = df

# Guardar el archivo con IDs únicos
fecha = datetime.now().strftime("%Y%m%d")
output_csv = f"match_mri_cdr_unicos_{fecha}.csv"
df_unicos.to_csv(output_csv, index=False)
print(f"Archivo con IDs únicos guardado en: {output_csv}")
