import os
import pandas as pd

# Rutas a los datos
mri_dirs = [
    "/home/rmbk/Documents/pacientes_sanos",
    "/home/rmbk/Documents/pacientes_enfermos",
    "/home/rmbk/Documents/pacientes_otros"
]
csv_path = "/home/rmbk/adnet/Multimodaldataset/mapeo_etiquetas.csv"
output_csv_path = "/home/rmbk/adnet/Multimodaldataset/match_mri_cdr.csv"

# Función para cargar datos de un directorio y seleccionar el archivo más reciente por ID
def cargar_datos_directorio_filtrado_por_fecha(directorio, categoria, ids_validos):
    print(f"📂 Cargando datos del directorio: {directorio} (Categoría: {categoria})")
    datos = []  # Ahora se acumulan todas las entradas sin seleccionar la más reciente
    for carpeta in os.listdir(directorio):
        carpeta_path = os.path.join(directorio, carpeta)
        if os.path.isdir(carpeta_path):
            # Extraer solo el ID base (OASXXXXX) de la carpeta
            id_base = carpeta.split('_')[0]
            # Solo considerar IDs presentes en mapeo_etiquetas.csv para evitar duplicados
            if id_base in ids_validos:  # Filtrar solo los IDs presentes en el CSV
                # Buscar solo archivos válidos (no ocultos, no carpetas, extensiones MRI típicas)
                extensiones_validas = ('.nii', '.nii.gz', '.img', '.hdr')
                archivos = [
                    os.path.join(carpeta_path, archivo)
                    for archivo in os.listdir(carpeta_path)
                    if os.path.isfile(os.path.join(carpeta_path, archivo))
                    and not archivo.startswith('.')
                    and archivo.lower().endswith(extensiones_validas)
                ]
                if not archivos:
                    print(f"⚠️  Carpeta vacía o sin archivos MRI válidos para ID {id_base}: {carpeta_path}")
                    continue  # Saltar carpetas vacías o sin archivos válidos
                # Obtener la fecha de modificación del archivo más reciente
                fecha_modificacion = max(os.path.getmtime(archivo) for archivo in archivos)
                datos.append({"OASISID": id_base, "categoria": categoria, "fecha_modificacion": fecha_modificacion, "n_archivos": len(archivos)})
    print(f"📊 Total de registros cargados desde {directorio}: {len(datos)}")
    return datos

# Cargar el CSV del CDR
print("🟢 Cargando el archivo CSV del CDR...")
cdr_data = pd.read_csv(csv_path)
print(f"✅ Archivo CSV cargado con éxito. Total de registros en el CSV: {len(cdr_data)}")

# Extraer solo el ID base (OASXXXXX) de la columna OASIS_session_label
if 'OASIS_session_label' in cdr_data.columns:
    cdr_data['OASISID'] = cdr_data['OASIS_session_label'].str.split('_').str[0]
    print("🔎 IDs extraídos de la columna OASIS_session_label.")
    # Agregar nueva columna IDMRI con el valor del ID extraído
    cdr_data['IDMRI'] = cdr_data['OASISID']
else:
    raise KeyError("❌ La columna 'OASIS_session_label' no se encuentra en el archivo CSV.")

# Obtener los IDs únicos del CSV
ids_cdr = set(cdr_data['OASISID'].unique())
print(f"🔢 Total de IDs únicos en el CSV: {len(ids_cdr)}")

# Usar la variable mri_dirs para iterar sobre los directorios y realizar el match con CDR
mri_data = []
for directorio in mri_dirs:
    print(f"Procesando directorio: {directorio}")
    for carpeta in os.listdir(directorio):
        carpeta_path = os.path.join(directorio, carpeta)
        if os.path.isdir(carpeta_path):
            id_base = carpeta.split('_')[0]
            if id_base in ids_cdr:  # Filtrar solo IDs presentes en CDR
                mri_data.append({"OASISID": id_base, "MRI_path": carpeta_path})

# Convertir datos de MRI a DataFrame
mri_data = pd.DataFrame(mri_data)

# Realizar el match entre CDR y MRI
print("🔗 Realizando el match entre CDR y MRI...")
cdr_matched = pd.merge(cdr_data, mri_data, on="OASISID", how="inner")
print(f"🟩 Total de registros combinados: {len(cdr_matched)}")

# Guardar el resultado en un archivo CSV
cdr_matched.to_csv(output_csv_path, index=False)
print(f"💾 Archivo combinado guardado en: {output_csv_path}")

# Mostrar los primeros registros combinados
print("👀 Primeros registros combinados (CDR + MRI):")
print(cdr_matched.head())

# Unificar los tres datasets en una sola variable
cdr_data = pd.read_csv("mapeo_etiquetas.csv")
mri_data = pd.read_csv("ultimo_diagnostico.csv")
union_data = pd.merge(cdr_data, mri_data, on="OASISID", how="inner")
print(f"Total de registros en el dataset unificado: {len(union_data)}")




