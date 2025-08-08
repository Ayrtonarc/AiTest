# import os
# import nibabel as nib
# import matplotlib.pyplot as plt
# from datetime import datetime

# # Configuración de logging
# import logging
# logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

# # Ruta al directorio FreeSurfer
# freesurfer_dir = "/home/rmbk/Documents/pacientes_enfermos"

# # Especifica el sujeto que quieres visualizar
# subject = "OAS30723_MR_d1179"

# # Ruta al archivo anatómico del sujeto
# anat_file = os.path.join(freesurfer_dir, subject, "mri", "brain.mgz")

# # Directorio para guardar las imágenes
# output_base_dir = "/home/rmbk/DC-10Net"
# output_dir = os.path.join(output_base_dir, subject)
# os.makedirs(output_dir, exist_ok=True)

# # Verificar si el archivo existe
# if not os.path.exists(anat_file):
#     logging.error(f"Archivo no encontrado: {anat_file}")
# else:
#     logging.info(f"Procesando archivo: {anat_file}")

#     # Intentar cargar el archivo anatómico
#     try:
#         anat_img = nib.load(anat_file)
#         anat_data = anat_img.get_fdata()

#         # Configurar el rango de slices
#         start_index = 109
#         end_index = 135

#         # Validar rangos
#         if start_index < 0 or end_index >= anat_data.shape[1]:
#             logging.error(f"Rango de slices inválido: {start_index} a {end_index}")
#         else:
#             for axial_index in range(start_index, end_index + 1):
#                 axial_slice = anat_data[:, axial_index, :]
#                 plt.imshow(axial_slice.T, cmap="gray", origin="lower")
#                 plt.axis("off")  # Quitar ejes

#                 # Agregar timestamp al nombre del archivo
#                 timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#                 output_file = os.path.join(output_dir, f"{subject}_slice_{axial_index}_{timestamp}.png")

#                 # Guardar la imagen sin márgenes ni bordes blancos
#                 plt.savefig(output_file, bbox_inches='tight', pad_inches=0)
#                 plt.close()  # Cerrar figura para liberar memoria
#                 logging.info(f"Slice {axial_index} guardado en: {output_file}")

#             logging.info(f"Procesamiento completo. Archivos guardados en {output_dir}")

#     except nib.filebasedimages.ImageFileError as nib_error:
#         logging.error(f"Error al cargar el archivo MGZ: {nib_error}")
#     except Exception as e:
#         logging.error(f"Error inesperado: {e}")



import os
import nibabel as nib
import matplotlib.pyplot as plt
from datetime import datetime

# Configuración de logging
import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")

# Ruta al directorio FreeSurfer
freesurfer_dir = "/home/rmbk/Documents/pacientes_sanos"

# Ruta al directorio de salida para guardar todas las imágenes de pacientes con demencia
output_base_dir = "/home/rmbk/DC-10Net/saludables"
os.makedirs(output_base_dir, exist_ok=True)  # Crear carpeta si no existe

# Iterar sobre todas las carpetas en el directorio FreeSurfer
for subject in os.listdir(freesurfer_dir):
    subject_path = os.path.join(freesurfer_dir, subject)
    anat_file = os.path.join(subject_path, "mri", "brain.mgz")

    # Verificar si el archivo anatómico existe
    if not os.path.exists(anat_file):
        logging.warning(f"Archivo no encontrado: {anat_file}")
        continue

    logging.info(f"Procesando archivo: {anat_file}")

    # Intentar cargar el archivo anatómico
    try:
        anat_img = nib.load(anat_file)
        anat_data = anat_img.get_fdata()

        # Configurar el rango de slices
        start_index = 109
        end_index = 135

        # Validar rangos
        if start_index < 0 or end_index >= anat_data.shape[1]:
            logging.error(f"Rango de slices inválido: {start_index} a {end_index} para {subject}")
            continue

        # Extraer y guardar los slices
        for axial_index in range(start_index, end_index + 1):
            axial_slice = anat_data[:, axial_index, :]
            plt.imshow(axial_slice.T, cmap="gray", origin="lower")
            plt.axis("off")  # Quitar ejes

            # Agregar "_0_" a la nomenclatura del archivo
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(output_base_dir, f"{subject}_0_slice_{axial_index}_{timestamp}.png")

            # Guardar la imagen sin márgenes ni bordes blancos
            plt.savefig(output_file, bbox_inches='tight', pad_inches=0)
            plt.close()  # Cerrar figura para liberar memoria
            logging.info(f"Slice {axial_index} guardado en: {output_file}")

    except nib.filebasedimages.ImageFileError as nib_error:
        logging.error(f"Error al cargar el archivo MGZ: {nib_error}")
    except Exception as e:
        logging.error(f"Error inesperado al procesar {anat_file}: {e}")

logging.info(f"Procesamiento completo. Imágenes guardadas en {output_base_dir}")
