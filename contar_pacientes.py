import os

# Ruta base de las carpetas de clases
clases_dir = "/home/rmbk/adnet/Multimodaldataset/clases"

# Verificar que la carpeta de clases existe
if not os.path.exists(clases_dir):
    raise ValueError(f"La carpeta '{clases_dir}' no existe. Verifica la ruta.")

# Contar pacientes en cada clase
print("Conteo de pacientes por clase:")
for class_folder in os.listdir(clases_dir):
    class_path = os.path.join(clases_dir, class_folder)

    # Verificar si es una carpeta
    if os.path.isdir(class_path):
        # Contar subcarpetas (cada subcarpeta representa un paciente)
        patient_count = len([patient for patient in os.listdir(class_path) if os.path.isdir(os.path.join(class_path, patient))])
        print(f"Clase '{class_folder}': {patient_count} pacientes")

print("Conteo completado.")