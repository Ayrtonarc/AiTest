import os
import shutil
import pandas as pd
from pathlib import Path

# Ruta al archivo CSV
csv_path = "/home/rmbk/adnet/Multimodaldataset/match_mri_cdr_unicos_20250603.csv"

# Ruta base de las imágenes PNG
base_img_path = "/home/rmbk/adnet/Multimodaldataset/imgz"

# Ruta de salida para las carpetas separadas por clases
output_base_dir = "/home/rmbk/adnet/Multimodaldataset/clases"
os.makedirs(output_base_dir, exist_ok=True)

# Cargar el archivo CSV
data = pd.read_csv(csv_path)

# Verificar que las columnas necesarias existan
if 'OASISID' not in data.columns or 'categoria_dx1' not in data.columns:
    raise ValueError("El archivo CSV debe contener las columnas 'OASISID' y 'categoria_dx1'.")

# Iterar sobre cada fila del CSV
for _, row in data.iterrows():
    subject_id = row['OASISID']  # Identificador único del sujeto
    subject_class = row['categoria_dx1']  # Clase del sujeto (por ejemplo, sano, enfermo, etc.)

    # Buscar la carpeta que contiene el OASISID en su nombre
    matching_dirs = list(Path(base_img_path).glob(f"*{subject_id}*"))

    # Verificar si se encontró una carpeta para el sujeto
    if not matching_dirs:
        print(f"Advertencia: No se encontró ninguna carpeta para el sujeto {subject_id}.")
        continue

    # Usar la primera carpeta encontrada (asumiendo que hay una única carpeta por sujeto)
    subject_img_dir = matching_dirs[0]

    # Crear la carpeta de la clase si no existe
    class_output_dir = os.path.join(output_base_dir, subject_class)
    os.makedirs(class_output_dir, exist_ok=True)

    # Crear la carpeta del paciente dentro de la clase
    patient_output_dir = os.path.join(class_output_dir, subject_id)
    os.makedirs(patient_output_dir, exist_ok=True)

    # Copiar todas las imágenes PNG del sujeto a la carpeta del paciente
    for img_file in subject_img_dir.glob("*.png"):
        output_img_path = os.path.join(patient_output_dir, img_file.name)
        shutil.copy(img_file, output_img_path)

    print(f"Imágenes del sujeto {subject_id} copiadas a la clase '{subject_class}' en la carpeta del paciente.")

print(f"Separación de clases completada. Las imágenes se guardaron en: {output_base_dir}")