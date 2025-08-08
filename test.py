import torch

# ====== Diagnóstico de entorno ======
print("Entrenamiento forzado en CPU.\n")
# ====================================
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import pandas as pd
import os
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_score, recall_score
import numpy as np
import time
import glob

# Definir la clase del conjunto de datos
class MultimodalDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None):
        # Cargar el archivo CSV y el directorio de imágenes
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

        # Verificar las columnas del archivo CSV
        print("Columnas disponibles en el archivo CSV:", self.data.columns)

        # Cambiar 'MRI_path' por 'OASISID' para construir las rutas de las imágenes
        if 'OASISID' not in self.data.columns or 'categoria_dx1' not in self.data.columns:
            raise KeyError("Las columnas 'OASISID' o 'categoria_dx1' no se encuentran en el archivo CSV. Verifique el archivo y actualice el código si es necesario.")

        # Verificar las etiquetas únicas en el conjunto de datos
        unique_labels = self.data['categoria_dx1'].unique()
        print("Etiquetas únicas en el conjunto de datos:", unique_labels)

        # Asegurarse de que todas las etiquetas están mapeadas correctamente
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Frontotemporal dementia': 2,
            'Lewy body dementia': 3,
            'Other dementia': 4,
            'Uncertain dementia': 5,
            'Vascular dementia': 6,
            'Parkinson dementia': 7  # Nueva etiqueta añadida
        }

        mapped_labels = [label_mapping[label] for label in unique_labels if label in label_mapping]
        print("Etiquetas mapeadas:", mapped_labels)

        if any(label < 0 or label >= len(label_mapping) for label in mapped_labels):
            raise ValueError(f"Se encontraron etiquetas fuera de rango. Asegúrese de que todas las etiquetas estén en el rango [0, {len(label_mapping) - 1}].")

    def __len__(self):
        # Devolver el número total de muestras en el conjunto de datos
        return len(self.data)

    def __getitem__(self, idx):
        # Obtener una fila del CSV y cargar la imagen correspondiente
        row = self.data.iloc[idx]
        
        # Buscar imágenes en subdirectorios usando 'OASISID'
        subdirs = [os.path.join(self.img_dir, d) for d in os.listdir(self.img_dir) if os.path.isdir(os.path.join(self.img_dir, d))]
        img_path = None
        for subdir in subdirs:
            possible_files = glob.glob(os.path.join(subdir, f"{row['OASISID']}*slice*.png"))
            if possible_files:
                img_path = possible_files[0]  # Tomar la primera coincidencia
                break

        if img_path is None:
            raise FileNotFoundError(f"No se encontró ninguna imagen para OASISID: {row['OASISID']} en los subdirectorios de {self.img_dir}.")

        image = Image.open(img_path).convert('RGB')
        
        # Nuevo mapeo SOLO para las 4 clases seleccionadas
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Uncertain dementia': 2,
            'Other dementia': 3
        }
        # Convertir la etiqueta categórica a un valor numérico
        if row['categoria_dx1'] not in label_mapping:
            raise ValueError(f"Etiqueta desconocida: {row['categoria_dx1']}. Verifique el archivo CSV.")
        label = label_mapping[row['categoria_dx1']]
        label = torch.tensor(label, dtype=torch.long)

        # Aplicar transformaciones a la imagen si están definidas
        if self.transform:
            image = self.transform(image)

        return image, label

# Definir la red neuronal
class MultimodalNet(nn.Module):
    def __init__(self, num_classes):
        super(MultimodalNet, self).__init__()
        # Bloque convolucional para procesar imágenes
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # Bloque completamente conectado para la clasificación
        self.fc = nn.Sequential(
            nn.Linear(32 * 33 * 33, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Pasar los datos a través del bloque convolucional
        x = self.cnn(x)
        # Aplanar las características extraídas
        x = x.view(x.size(0), -1)
        # Pasar las características a través del bloque completamente conectado
        x = self.fc(x)
        return x

# Hiperparámetros
batch_size = 32  # Tamaño del lote
learning_rate = 0.001  # Tasa de aprendizaje
num_epochs = 100  # Número de épocas
num_classes = 8  # Número de clases (ajustar según el problema)

# Transformaciones de datos con data augmentation
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop((132, 132), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalizar los valores de los píxeles
])

# Cargar los conjuntos de datos
csv_path = "/home/armada/Documents/Multimodaldataset/match_mri_cdr_unicos_20250603.csv"
img_dir = "/home/armada/Documents/Multimodaldataset/imgz"
dataset = MultimodalDataset(csv_path, img_dir, transform=transform)

# Dividir el conjunto de datos en entrenamiento, validación y prueba
# Calcular los tamaños de cada subconjunto
total_samples = len(dataset)
train_size = int(0.70 * total_samples)
val_size = int(0.15 * total_samples)
test_size = total_samples - train_size - val_size

# Dividir el conjunto de datos
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

# Crear DataLoaders para cada subconjunto
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Funciones de entrenamiento y evaluación con métricas y registro
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()  # Configurar el modelo en modo de entrenamiento
    running_loss = 0.0
    correct = 0
    total = 0

    loader_tqdm = tqdm(loader, desc="Entrenando (train)", leave=False)
    for images, labels in loader_tqdm:
        # Aquí se procesan los datos de MRI
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()  # Reiniciar los gradientes
        outputs = model(images)  # Pasada hacia adelante
        loss = criterion(outputs, labels)  # Calcular la pérdida
        loss.backward()  # Retropropagación
        optimizer.step()  # Actualizar los pesos

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else float('nan')
    epoch_acc = correct / total if total > 0 else float('nan')
    return epoch_loss, epoch_acc

def eval_one_epoch(model, loader, criterion, device):
    model.eval()  # Configurar el modelo en modo de evaluación
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    all_preds = []
    all_labels = []
    all_probs = []  # Para todas las clases

    loader_tqdm = tqdm(loader, desc="Evaluando (val)", leave=False)
    with torch.no_grad():
        for images, labels in loader_tqdm:
            # Aquí se procesan los datos de MRI
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # Pasada hacia adelante
            loss = criterion(outputs, labels)  # Calcular la pérdida
            val_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Guardar probabilidades de todas las clases para AUC multiclase
            probs = torch.softmax(outputs, dim=1).cpu().numpy()  # shape: (batch, num_classes)
            all_probs.append(probs)

            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    if total_val == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    val_loss /= total_val
    val_acc = correct_val / total_val

    # Cambiar el parámetro 'average' a 'macro' para manejar problemas multiclase
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)  # Precisión
    sens = recall_score(all_labels, all_preds, average='macro', zero_division=0)  # Sensibilidad

    # Adaptar para AUC multiclase
    from sklearn.preprocessing import label_binarize
    all_labels_bin = label_binarize(all_labels, classes=np.arange(len(set(all_preds + all_labels))))
    all_probs_concat = np.concatenate(all_probs, axis=0)  # (total_samples, num_classes)
    try:
        auc_val = roc_auc_score(all_labels_bin, all_probs_concat, average='macro', multi_class='ovr')
    except:
        auc_val = float('nan')

    # Calcular matriz de confusión
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(set(all_labels + all_preds)))))
    print("\nMatriz de confusión (val):")
    print(cm)

    return val_loss, val_acc, prec, sens, auc_val, len(all_labels)

# Bucle principal de entrenamiento con registro
if __name__ == "__main__":


    # Balanceo de clases: Cognitively normal, AD Dementia, Other dementia, Uncertain dementia
    df = dataset.data.copy()
    clases_usar = ['Cognitively normal', 'AD Dementia', 'Other dementia', 'Uncertain dementia']
    df_filtrado = df[df['categoria_dx1'].isin(clases_usar)]
    # Balancear a la clase mayoritaria
    max_n = df_filtrado['categoria_dx1'].value_counts().max()
    df_cog = df_filtrado[df_filtrado['categoria_dx1'] == 'Cognitively normal'].sample(n=max_n, replace=True, random_state=42)
    df_ad = df_filtrado[df_filtrado['categoria_dx1'] == 'AD Dementia'].sample(n=max_n, replace=True, random_state=42)
    df_other = df_filtrado[df_filtrado['categoria_dx1'] == 'Other dementia'].sample(n=max_n, replace=True, random_state=42)
    df_uncertain = df_filtrado[df_filtrado['categoria_dx1'] == 'Uncertain dementia'].sample(n=max_n, replace=True, random_state=42)
    df_balanced = pd.concat([df_cog, df_ad, df_other, df_uncertain], ignore_index=True)
    dataset.data = df_balanced.reset_index(drop=True)
    print("\n===== Distribución de clases balanceada =====")
    print(dataset.data['categoria_dx1'].value_counts())
    print("Total de muestras:", len(dataset))
    print("========================================================\n")

    # Mostrar el conteo de clases después del balanceo
    print("\n===== Distribución de clases en el dataset balanceado =====")
    class_counts = dataset.data['categoria_dx1'].value_counts()
    for clase, count in class_counts.items():
        print(f"{clase}: {count}")
    print("=========================================================\n")

    # Volver a calcular los splits y dataloaders con el dataset balanceado
    total_samples = len(dataset)
    train_size = int(0.70 * total_samples)
    val_size = int(0.15 * total_samples)
    test_size = total_samples - train_size - val_size
    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


    # =================== BALANCE DE CLASES CON PESOS ===================
    # Se calcula el peso de cada clase de forma proporcional para la función de pérdida
    # Esto penaliza más los errores en clases poco representadas
    # Ejemplo de pesos calculados automáticamente:
    #   Cognitively normal: 0.193
    #   AD Dementia: 0.499
    #   Uncertain dementia: 2.398
    #   Other dementia: 2.404
    #   Lewy body dementia: 9.617
    #   Vascular dementia: 16.027
    #   Parkinson dementia: 24.036
    #   Frontotemporal dementia: 28.843
    # Estos valores pueden variar según la distribución real del dataset.
    # Se recomienda usar compute_class_weight para calcularlos automáticamente.

    from sklearn.utils.class_weight import compute_class_weight
    # Nuevo mapeo solo para las clases seleccionadas
    label_map = {
        'Cognitively normal': 0,
        'AD Dementia': 1,
        'Uncertain dementia': 2,
        'Other dementia': 3
    }
    all_labels = dataset.data['categoria_dx1'].map(label_map).values
    class_weights = compute_class_weight('balanced', classes=np.arange(4), y=all_labels)
    # Comentario: Los pesos calculados se aplican a la función de pérdida para balancear el entrenamiento.
    # Puedes imprimirlos si lo deseas:
    print("Pesos de clase para CrossEntropyLoss:", class_weights)
    class_weights = torch.tensor(class_weights, dtype=torch.float).to("cpu")


    # Mostrar la distribución de clases en los subconjuntos
    print("===== Distribución de clases en el set de entrenamiento =====")
    train_labels = [dataset.data.iloc[i]['categoria_dx1'] for i in train_dataset.indices]
    train_counts = pd.Series(train_labels).value_counts()
    for clase, count in train_counts.items():
        print(f"{clase}: {count}")
    print("===========================================================\n")

    print("===== Distribución de clases en el set de validación =======")
    val_labels = [dataset.data.iloc[i]['categoria_dx1'] for i in val_dataset.indices]
    val_counts = pd.Series(val_labels).value_counts()
    for clase, count in val_counts.items():
        print(f"{clase}: {count}")
    print("===========================================================\n")

    print("===== Distribución de clases en el set de prueba ===========")
    test_labels = [dataset.data.iloc[i]['categoria_dx1'] for i in test_dataset.indices]
    test_counts = pd.Series(test_labels).value_counts()
    for clase, count in test_counts.items():
        print(f"{clase}: {count}")
    print("===========================================================\n")

    device = torch.device("cpu")  # Forzar uso de CPU
    model = MultimodalNet(num_classes=4).to(device)  # Inicializar el modelo con 4 clases
    criterion = nn.CrossEntropyLoss(weight=class_weights)  # Función de pérdida balanceada
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)  # Optimizador con regularización L2

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    precs, senss, aucs = [], [], []

    start_time = time.time()  # Registrar el tiempo de inicio

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, prec, sens, auc_val, _ = eval_one_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        precs.append(prec)
        senss.append(sens)
        aucs.append(auc_val)

        print(f"Resultados -> Train Loss: {train_loss:.6f}, Train Acc: {train_acc:.6f} | "
              f"Val Loss: {val_loss:.6f}, Val Acc: {val_acc:.6f}, "
              f"Prec: {prec:.6f}, Sens: {sens:.6f}, AUC: {auc_val:.6f}")

    end_time = time.time()  # Registrar el tiempo de finalización
    total_time = end_time - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\n⏱️ Tiempo total de entrenamiento: {int(hours)} horas, {int(minutes)} minutos y {int(seconds)} segundos.")

    log_file = "training_log_multimodalJUN.xlsx"  # Archivo de registro

    # Filtrar valores None antes de calcular el promedio de 'specs'
    filtered_specs = [s for s in senss if s is not None]
    if filtered_specs:
        avg_spec = round(np.mean(filtered_specs), 6)
    else:
        avg_spec = 'N/A'  # No aplicable

    # Asegurarse de que el promedio de AUC se calcule correctamente
    if aucs:
        avg_auc = round(np.mean([auc for auc in aucs if not np.isnan(auc)]), 6)  # Filtrar valores NaN y calcular el promedio
    else:
        avg_auc = float('nan')

    # Actualizar el resumen final con 6 decimales
    summary_row = {
        "Epochs": num_epochs,
        "Batch Size": batch_size,
        "Learning Rate": learning_rate,
        "Avg Train Loss": round(np.mean(train_losses), 6),
        "Avg Val Loss": round(np.mean(val_losses), 6),
        "Avg Accuracy": round(np.mean(train_accs), 6),
        "Avg Precision": round(np.mean(precs), 6),
        "Avg Sensitivity": round(np.mean(senss), 6),
        "Avg Specificity": avg_spec,  # Usar el valor filtrado
        "Avg AUC": avg_auc,  # Usar el promedio calculado
        "Training Time (h:m:s)": f"{int(hours)}:{int(minutes)}:{int(seconds)}"
    }

    if os.path.exists(log_file):
        existing_df = pd.read_excel(log_file)
        summary_df = pd.concat([existing_df, pd.DataFrame([summary_row])], ignore_index=True)
    else:
        summary_df = pd.DataFrame([summary_row])

    summary_df.to_excel(log_file, index=False)  # Guardar el registro en un archivo Excel
    print(f"✅ Entrenamiento completado y log guardado en '{log_file}'.")