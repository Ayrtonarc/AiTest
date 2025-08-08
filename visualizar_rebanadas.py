import os
import nibabel as nib
import matplotlib.pyplot as plt

# Ruta al directorio FreeSurfer
freesurfer_dir = "/home/rmbk/Documents/Duplicados otrostipos dem/"

# Especifica el sujeto que quieres visualizar
subject = "OAS31419_MR_d0037"

# Ruta al archivo anatómico del sujeto
anat_file = os.path.join(freesurfer_dir, subject, "mri", "brain.mgz")

# Directorio para guardar las imágenes
output_base_dir = ""
output_dir = os.path.join(output_base_dir, subject)  # Crear subdirectorio para el sujeto
os.makedirs(output_dir, exist_ok=True)  # Crear directorio si no existe

# Verificar si el archivo existe
if not os.path.exists(anat_file):
    print(f"Archivo no encontrado: {anat_file}")
else:
    print(f"Procesando: {anat_file}")

    # Cargar el volumen
    try:
        anat_img = nib.load(anat_file)
        anat_data = anat_img.get_fdata()

        # Configurar el rango de slices (puedes ajustar según tus necesidades)
        start_index = anat_data.shape[1] // 4  # Inicio en un cuarto de la profundidad
        end_index = 3 * anat_data.shape[1] // 4  # Fin en tres cuartos de la profundidad
        step = 5  # Extraer una rebanada cada 5 índices

        # Extraer y guardar múltiples rebanadas
        for axial_index in range(start_index, end_index, step):
            # Verifica que el índice esté dentro del rango válido
            if 0 <= axial_index < anat_data.shape[1]:
                # Extraer la rebanada axial
                axial_slice = anat_data[:, axial_index, :]

                # Visualizar la rebanada
                plt.imshow(axial_slice.T, cmap="gray", origin="lower")  # Transpuesta para orientación correcta
                plt.title(f"Corte axial - Slice {axial_index} - {subject}")
                plt.axis("off")

                # Guardar el gráfico como imagen
                output_file = os.path.join(output_dir, f"{subject}_axial_slice_{axial_index}.png")
                plt.savefig(output_file)
                print(f"Gráfico guardado como {output_file}")

                # Mostrar el gráfico (opcional, puedes comentar esta línea para evitar mostrar todas)
                # plt.show()

            else:
                print(f"Índice fuera de rango: {axial_index}")

        print(f"Todas las rebanadas guardadas en {output_dir}")
    except Exception as e:
        print(f"Error al procesar {anat_file}: {e}")