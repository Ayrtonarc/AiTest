import torch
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


# Dataset multimodal original: solo CDR como variable tabular

# Dataset multimodal: usa CDR o CDRSUM y Centiloid, emparejando ambos CSVs por OASISID
class MultimodalDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None, centiloid_csv=None):
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform

        # Si se proporciona el CSV de Centiloid, emparejar por OASISID
        if centiloid_csv:
            centiloid_df = pd.read_csv(centiloid_csv)
            # Solo columnas relevantes
            centiloid_df = centiloid_df[['OASISID', 'Centiloid_fBP_TOT_CORTMEAN']]
            self.data = pd.merge(self.data, centiloid_df, on='OASISID', how='left')

        print("Columnas disponibles en el archivo CSV principal:", self.data.columns)

        required_cols = ['OASISID', 'categoria_dx1']
        for col in required_cols:
            if col not in self.data.columns:
                raise KeyError(f"La columna '{col}' no se encuentra en el archivo CSV. Verifique el archivo y actualice el código si es necesario.")

        # Verificar que exista CDR o CDRSUM
        if 'CDR' not in self.data.columns and 'CDRSUM' not in self.data.columns:
            raise KeyError("No se encontró ninguna columna 'CDR' ni 'CDRSUM' en el archivo CSV.")

        unique_labels = self.data['categoria_dx1'].unique()
        print("Etiquetas únicas en el conjunto de datos:", unique_labels)

        # 8 clases originales
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Frontotemporal dementia': 2,
            'Lewy body dementia': 3,
            'Other dementia': 4,
            'Uncertain dementia': 5,
            'Vascular dementia': 6,
            'Parkinson dementia': 7
        }
        # Filtrar solo las 8 clases válidas
        self.data = self.data[self.data['categoria_dx1'].isin(label_mapping.keys())].reset_index(drop=True)
        # Contar muestras por clase
        self.class_counts = self.data['categoria_dx1'].value_counts().to_dict()
        print("Muestras por clase:")
        for clase, count in self.class_counts.items():
            print(f"  {clase}: {count}")
        unique_labels = self.data['categoria_dx1'].unique()
        mapped_labels = [label_mapping[label] for label in unique_labels if label in label_mapping]
        print("Etiquetas mapeadas:", mapped_labels)
        if any(label < 0 or label >= len(label_mapping) for label in mapped_labels):
            raise ValueError(f"Se encontraron etiquetas fuera de rango. Asegúrese de que todas las etiquetas estén en el rango [0, {len(label_mapping) - 1}].")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        subdirs = [os.path.join(self.img_dir, d) for d in os.listdir(self.img_dir) if os.path.isdir(os.path.join(self.img_dir, d))]
        img_path = None
        for subdir in subdirs:
            possible_files = glob.glob(os.path.join(subdir, f"{row['OASISID']}*slice*.png"))
            if possible_files:
                img_path = possible_files[0]
                break
        if img_path is None:
            raise FileNotFoundError(f"No se encontró ninguna imagen para OASISID: {row['OASISID']} en los subdirectorios de {self.img_dir}.")
        image = Image.open(img_path).convert('RGB')

        # Usar el mapeo de 8 clases ya filtrado en self.data
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Frontotemporal dementia': 2,
            'Lewy body dementia': 3,
            'Other dementia': 4,
            'Uncertain dementia': 5,
            'Vascular dementia': 6,
            'Parkinson dementia': 7
        }
        label = label_mapping[row['categoria_dx1']]
        label = torch.tensor(label, dtype=torch.long)

        # Usar CDR si existe, si no usar CDRSUM
        if 'CDR' in self.data.columns:
            cdr_value = row['CDR']
        elif 'CDRSUM' in self.data.columns:
            cdr_value = row['CDRSUM']
        else:
            cdr_value = 0.0

        # Usar Centiloid si existe
        centiloid_value = row['Centiloid_fBP_TOT_CORTMEAN'] if 'Centiloid_fBP_TOT_CORTMEAN' in self.data.columns else 0.0
        tabular = torch.tensor([cdr_value, centiloid_value], dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, tabular, label

# Definir la red neuronal



# Modelo multimodal: imagen (CNN) + tabular (CDR + Centiloid)
class MultimodalNet(nn.Module):
    def __init__(self, num_classes):
        super(MultimodalNet, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        # MLP para tabular (CDR + Centiloid, entrada de 2 valores)
        self.tabular_mlp = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 8),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 33 * 33 + 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_img, x_tabular):
        x = self.cnn(x_img)
        x = x.view(x.size(0), -1)
        x_tabular_feat = self.tabular_mlp(x_tabular)
        x_concat = torch.cat([x, x_tabular_feat], dim=1)
        out = self.fc(x_concat)
        return out

# Hiperparámetros
batch_size = 32  # Tamaño del lote
learning_rate = 0.001  # Tasa de aprendizaje
num_epochs = 100  # Número de épocas
num_classes = 8  # Número de clases (todas las originales)

# Transformaciones de datos
transform = transforms.Compose([
    transforms.Resize((132, 132)),  # Redimensionar las imágenes
    transforms.ToTensor(),  # Convertir a tensores
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalizar los valores de los píxeles
])

# Cargar los conjuntos de datos


# Integrar Centiloid
csv_path = "/home/armada/Documents/Multimodaldataset/match_mri_cdr_unicos_20250603.csv"
csv_path_centiloid = "/home/armada/Documents/Multimodaldataset/centiloid_emparejado_solo_ids_comunes.csv"
img_dir = "/home/armada/Documents/Multimodaldataset/imgz"
dataset = MultimodalDataset(csv_path, img_dir, transform=transform, centiloid_csv=csv_path_centiloid)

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
    for images, cdrs, labels in loader_tqdm:
        images, cdrs, labels = images.to(device), cdrs.to(device), labels.to(device)
        optimizer.zero_grad()  # Reiniciar los gradientes
        outputs = model(images, cdrs)  # Pasada hacia adelante multimodal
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
    all_probs = []

    loader_tqdm = tqdm(loader, desc="Evaluando (val)", leave=False)
    with torch.no_grad():
        for images, cdrs, labels in loader_tqdm:
            images, cdrs, labels = images.to(device), cdrs.to(device), labels.to(device)
            outputs = model(images, cdrs)  # Pasada hacia adelante multimodal
            loss = criterion(outputs, labels)  # Calcular la pérdida
            val_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Para multiclase, usar la probabilidad máxima por muestra
            probs = torch.softmax(outputs, dim=1).max(dim=1)[0]
            all_probs.extend(probs.cpu().numpy())

            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    if total_val == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    val_loss /= total_val
    val_acc = correct_val / total_val

    # Métricas multiclase
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    sens = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    try:
        auc_val = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except:
        auc_val = float('nan')

    return val_loss, val_acc, prec, sens, auc_val, len(all_labels)

# Bucle principal de entrenamiento con registro
if __name__ == "__main__":
    # Forzar uso de CPU para evitar errores de CUDA en GPU antigua/no soportada
    device = torch.device("cpu")
    print("Entrenamiento forzado en CPU.")
    model = MultimodalNet(num_classes=num_classes).to(device)  # Inicializar el modelo
    criterion = nn.CrossEntropyLoss()  # Función de pérdida
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Optimizador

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
    # Obtener muestras por clase para logging
    if hasattr(dataset, 'class_counts'):
        samples_per_class = dataset.class_counts
    else:
        # fallback
        samples_per_class = {}
    # Mostrar en terminal
    print("\nMuestras por clase usadas en el entrenamiento:")
    for clase, count in samples_per_class.items():
        print(f"  {clase}: {count}")

    summary_row = {
        "Epochs": num_epochs,
        "Batch Size": batch_size,
        "Learning Rate": learning_rate,
        "Samples Used": len(dataset),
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