import pandas as pd
import os
from pathlib import Path
import nibabel as nib
import matplotlib.pyplot as plt
from datetime import datetime
import logging

# Configuración de logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

# Cargar el archivo CSV
csv_path = "/home/rmbk/adnet/Multimodaldataset/match_mri_cdr_unicos_20250603.csv"
data = pd.read_csv(csv_path)

# Mostrar las primeras filas del DataFrame
print(data.head())

# Carpetas de pacientes
folders = [
    "/home/rmbk/Documents/pacientes_sanos",
    "/home/rmbk/Documents/pacientes_enfermos",
    "/home/rmbk/Documents/pacientes_otros",
]

# Ruta al directorio de salida para guardar las imágenes
output_base_dir = "/home/rmbk/adnet/Multimodaldataset/imgz"
os.makedirs(output_base_dir, exist_ok=True)  # Crear carpeta si no existe

# Función para buscar archivos brain.mgz y extraer exactamente 27 rebanadas
def process_brain_mgz(folder_path, output_dir):
    try:
        folder = Path(folder_path)
        if folder.exists() and folder.is_dir():
            brain_files = list(folder.rglob("brain.mgz"))
            if brain_files:
                for brain_file in brain_files:
                    logging.info(f"Procesando archivo: {brain_file}")
                    try:
                        anat_img = nib.load(str(brain_file))
                        anat_data = anat_img.get_fdata()

                        # Configurar el rango de slices para obtener exactamente 27 rebanadas
                        total_slices = anat_data.shape[1]
                        center_slice = total_slices // 2
                        start_index = center_slice - 13  # 13 slices antes del centro
                        end_index = center_slice + 13   # 13 slices después del centro

                        # Validar rangos
                        if start_index < 0 or end_index >= total_slices:
                            logging.error(f"Rango de slices inválido: {start_index} a {end_index} para {brain_file}")
                            continue

                        # Validar estructura de la ruta
                        if len(brain_file.parts) < 3:
                            logging.error(f"Estructura de ruta inesperada para {brain_file}")
                            continue
                        subject_name = brain_file.parts[-3]

                        # Crear subcarpeta para el sujeto
                        subject_output_dir = os.path.join(output_dir, subject_name)
                        os.makedirs(subject_output_dir, exist_ok=True)

                        # Extraer y guardar exactamente 27 slices
                        for i, axial_index in enumerate(range(start_index, end_index + 1)):
                            axial_slice = anat_data[:, axial_index, :]
                            plt.imshow(axial_slice.T, cmap="gray", origin="lower")
                            plt.axis("off")
                            output_file = os.path.join(subject_output_dir, f"{subject_name}_slice_{i+1:02d}.png")
                            plt.savefig(output_file, bbox_inches='tight', pad_inches=0)
                            plt.close()
                            logging.info(f"Slice {i+1:02d} (axial {axial_index}) guardado en: {output_file}")
                        import gc
                        gc.collect()
                    except nib.filebasedimages.ImageFileError as nib_error:
                        logging.error(f"Error al cargar el archivo MGZ: {nib_error}")
                    except Exception as e:
                        logging.error(f"Error inesperado al procesar {brain_file}: {e}")
            else:
                logging.warning(f"No se encontraron archivos brain.mgz en {folder_path}")
        else:
            logging.error(f"La carpeta no existe o no es válida: {folder_path}")
    except Exception as e:
        logging.error(f"Error al procesar la carpeta {folder_path}: {e}")

# Procesar cada carpeta
for folder in folders:
    process_brain_mgz(folder, output_base_dir)

# Procesar solo el primer MRI del CSV para validación
first_subject = data.iloc[0]
subject_id = first_subject['subject_id']  # Ajusta según la columna que contenga el ID del sujeto
subject_path = Path(f"/home/rmbk/Documents/pacientes_sanos/{subject_id}/mri/brain.mgz")

if subject_path.exists():
    logging.info(f"Procesando el primer MRI: {subject_path}")
    try:
        anat_img = nib.load(str(subject_path))
        anat_data = anat_img.get_fdata()

        # Configurar el rango de slices para el hipocampo (109 al 135)
        start_index = 109
        end_index = 135

        # Validar rangos
        if start_index < 0 or end_index >= anat_data.shape[1]:
            logging.error(f"Rango de slices inválido: {start_index} a {end_index} para {subject_path}")
        else:
            # Crear subcarpeta para el sujeto
            subject_output_dir = os.path.join(output_base_dir, subject_id)
            os.makedirs(subject_output_dir, exist_ok=True)

            # Extraer y guardar exactamente 27 slices
            for i, axial_index in enumerate(range(start_index, end_index + 1)):
                axial_slice = anat_data[:, axial_index, :]
                plt.imshow(axial_slice.T, cmap="gray", origin="lower")
                plt.axis("off")
                output_file = os.path.join(subject_output_dir, f"{subject_id}_slice_{i+1:02d}.png")
                plt.savefig(output_file, bbox_inches='tight', pad_inches=0)
                plt.close()
                logging.info(f"Slice {i+1:02d} (axial {axial_index}) guardado en: {output_file}")

    except nib.filebasedimages.ImageFileError as nib_error:
        logging.error(f"Error al cargar el archivo MGZ: {nib_error}")
    except Exception as e:
        logging.error(f"Error inesperado al procesar {subject_path}: {e}")
else:
    logging.warning(f"Archivo no encontrado: {subject_path}")

logging.info(f"Procesamiento completo. Imágenes guardadas en {output_base_dir}")

