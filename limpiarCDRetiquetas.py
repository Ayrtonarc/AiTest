import pandas as pd

# Ruta del archivo CSV
ruta_csv = '../Multimodaldataset/OASIS3_UDSb4_cdr.csv'

# Cargar el archivo CSV en un DataFrame
try:
    df = pd.read_csv(ruta_csv)
    print("Archivo CSV importado con éxito.")

    # Mostrar la distribución de las etiquetas en la columna 'dx1'
    print("Distribución de etiquetas en la columna 'dx1':")
    print(df['dx1'].value_counts())

    # Diccionario de mapeo para agrupar etiquetas
    mapeo_etiquetas = {
        'Cognitively normal': 'Cognitively normal',
        'Cognitively normal, No dementia': 'Cognitively normal',
        'AD Dementia': 'AD Dementia',
        'AD dem w/depresss, not contribut': 'AD Dementia',
        'AD dem w/depresss, contribut': 'AD Dementia',
        'DAT': 'AD Dementia',
        'DAT* variants': 'AD Dementia',
        'uncertain dementia': 'Uncertain dementia',
        'Unc: ques. Impairment': 'Uncertain dementia',
        'uncertain': 'Uncertain dementia',
        'possible NON AD dem': 'Uncertain dementia',
        'Vascular Demt, primary': 'Vascular dementia',
        'Vascular Demt, secondary': 'Vascular dementia',
        'DAT w/CVD contribut': 'Vascular dementia',
        'AD dem w/CVD contribut*': 'Vascular dementia',
        'Frontotemporal demt. prim': 'Frontotemporal dementia',
        'Frontotemporal demt. secn': 'Frontotemporal dementia',
        'AD dem/FLD prior to AD dem': 'Frontotemporal dementia',
        'Dementia/PD, primary': 'Parkinson dementia',
        'DLBD, primary': 'Lewy body dementia',
        'DLBD, secondary': 'Lewy body dementia'
    }

    # Mapear las etiquetas de dx1 a las categorías
    df['categoria_dx1'] = df['dx1'].map(mapeo_etiquetas).fillna('Other dementia')

    # Calcular la distribución de las categorías
    distribucion_categorias = df['categoria_dx1'].value_counts()

    # Mostrar la distribución agrupada
    print("Distribución agrupada de etiquetas:")
    print(distribucion_categorias)

    # Asegúrate de que la columna 'days_to_visit' sea numérica
    df['days_to_visit'] = pd.to_numeric(df['days_to_visit'], errors='coerce')

    # Filtrar por el último diagnóstico de cada paciente
    ultimo_diagnostico = df.loc[df.groupby('OASISID')['days_to_visit'].idxmax()]

    # Verificar si hay IDs repetidos en el resultado final
    duplicados = ultimo_diagnostico[ultimo_diagnostico.duplicated(subset=['OASISID'], keep=False)]
    if not duplicados.empty:
        print("Se encontraron IDs repetidos en el resultado final:")
        print(duplicados)
    else:
        print("No se encontraron IDs repetidos en el resultado final.")

    # Mostrar las primeras filas del resultado
    print("Últimos diagnósticos por paciente:")
    print(ultimo_diagnostico)

    # Guardar el resultado en un nuevo archivo CSV
    nuevo_archivo = 'mapeo_etiquetas.csv'
    ultimo_diagnostico.to_csv(nuevo_archivo, index=False)
    print(f"Archivo guardado como: {nuevo_archivo}")
except FileNotFoundError:
    print(f"Error: No se encontró el archivo en la ruta especificada: {ruta_csv}")
except Exception as e:
    print(f"Error al procesar el archivo CSV: {e}")