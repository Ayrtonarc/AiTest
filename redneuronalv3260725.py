import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import pandas as pd
import os
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_score, recall_score, confusion_matrix
import numpy as np
import time
import glob
import seaborn as sns
import matplotlib.pyplot as plt

# Definir la clase del conjunto de datos


# Dataset multimodal original: solo CDR como variable tabular

# Dataset multimodal: usa CDR o CDRSUM y Centiloid, emparejando ambos CSVs por OASISID
class MultimodalDataset(Dataset):
    printed_info = False  # Variable de clase para controlar el print
    def __init__(self, csv_path, img_dir, transform=None, centiloid_csv=None, faq_csv=None, npiq_csv=None, d1diag_csv=None):
        self.data = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.transform = transform
        # Integrar Diagnóstico Clínico Global (D1) si se proporciona
        if d1diag_csv:
            d1_df = pd.read_csv(d1diag_csv)
            # Normalizar nombre de columna OASISID si es necesario
            if 'OASISID' not in d1_df.columns:
                oasisid_col = [col for col in d1_df.columns if 'OASISID' in col.upper()]
                if oasisid_col:
                    d1_df = d1_df.rename(columns={oasisid_col[0]: 'OASISID'})
            # Seleccionar última visita por OASISID
            if 'days_to_visit' in d1_df.columns:
                d1_df = d1_df.sort_values(['OASISID', 'days_to_visit'])
                d1_last = d1_df.groupby('OASISID').tail(1)
            else:
                d1_last = d1_df.groupby('OASISID').tail(1)
            # Seleccionar columnas relevantes de diagnóstico y etiología
            d1_cols = [
                'NORMCOG', 'DEMENTED', 'MCIAMEM', 'MCIAPLUS', 'PROBAD', 'POSSAD',
                'DLB', 'VASC', 'FTD', 'PSP', 'CORT', 'PRION', 'DEP', 'OTHPSY', 'PARK', 'STROKE'
            ]
            d1_cols_present = [col for col in d1_cols if col in d1_last.columns]
            d1_last = d1_last[['OASISID'] + d1_cols_present]
            # Unir al dataframe principal
            self.data = pd.merge(self.data, d1_last, on='OASISID', how='left')
        # Integrar NPI-Q si se proporciona
        if npiq_csv:
            npiq_df = pd.read_csv(npiq_csv)
            # Normalizar nombre de columna OASISID si es necesario
            if 'OASISID' not in npiq_df.columns:
                oasisid_col = [col for col in npiq_df.columns if 'OASISID' in col.upper()]
                if oasisid_col:
                    npiq_df = npiq_df.rename(columns={oasisid_col[0]: 'OASISID'})
            # Seleccionar última visita por OASISID
            if 'days_to_visit' in npiq_df.columns:
                npiq_df = npiq_df.sort_values(['OASISID', 'days_to_visit'])
                npiq_last = npiq_df.groupby('OASISID').tail(1)
            else:
                npiq_last = npiq_df.groupby('OASISID').tail(1)
            # Seleccionar columnas NPI-Q relevantes (síntomas y severidad)
            npiq_cols = [
                'DEL', 'DELSEV', 'HALL', 'HALLSEV', 'AGIT', 'AGITSEV', 'DEPD', 'DEPDSEV',
                'ANX', 'ANXSEV', 'ELAT', 'ELATSEV', 'APA', 'APASEV', 'DISN', 'DISNSEV',
                'IRR', 'IRRSEV', 'MOT', 'MOTSEV', 'NITE', 'NITESEV', 'APP', 'APPSEV'
            ]
            npiq_cols_present = [col for col in npiq_cols if col in npiq_last.columns]
            npiq_last = npiq_last[['OASISID'] + npiq_cols_present]
            # Unir al dataframe principal
            self.data = pd.merge(self.data, npiq_last, on='OASISID', how='left')

        # Si se proporciona el CSV de Centiloid, emparejar por OASISID
        if centiloid_csv:
            centiloid_df = pd.read_csv(centiloid_csv)
            # Solo columnas relevantes
            centiloid_df = centiloid_df[['OASISID', 'Centiloid_fBP_TOT_CORTMEAN']]
            self.data = pd.merge(self.data, centiloid_df, on='OASISID', how='left')

        # Integrar FAQ si se proporciona
        if faq_csv:
            faq_df = pd.read_csv(faq_csv)
            # Normalizar nombre de columna OASISID si es necesario
            if 'OASISID' not in faq_df.columns:
                # Buscar columna similar
                oasisid_col = [col for col in faq_df.columns if 'OASISID' in col.upper()]
                if oasisid_col:
                    faq_df = faq_df.rename(columns={oasisid_col[0]: 'OASISID'})
            # Seleccionar última visita por OASISID
            if 'days_from_entry' in faq_df.columns:
                faq_df = faq_df.sort_values(['OASISID', 'days_from_entry'])
                faq_last = faq_df.groupby('OASISID').tail(1)
            elif 'daysfromentry' in faq_df.columns:
                faq_df = faq_df.sort_values(['OASISID', 'daysfromentry'])
                faq_last = faq_df.groupby('OASISID').tail(1)
            else:
                # Si no hay columna de días, tomar el último registro por OASISID
                faq_last = faq_df.groupby('OASISID').tail(1)
            # Seleccionar columnas FAQ relevantes (las que contienen 'FAQ' o 'faq' en el nombre, o el score total)
            faq_cols = [col for col in faq_last.columns if 'FAQ' in col.upper() or 'FAS' in col.upper() or 'TOTAL' in col.upper()]
            if not faq_cols:
                # Si no se encuentran, tomar todas menos OASISID y días
                faq_cols = [col for col in faq_last.columns if col not in ['OASISID', 'days_from_entry', 'daysfromentry']]
            faq_last = faq_last[['OASISID'] + faq_cols]
            # Unir al dataframe principal
            self.data = pd.merge(self.data, faq_last, on='OASISID', how='left')

        # print("Columnas disponibles en el archivo CSV principal:", self.data.columns)

        required_cols = ['OASISID', 'categoria_dx1']
        for col in required_cols:
            if col not in self.data.columns:
                raise KeyError(f"La columna '{col}' no se encuentra en el archivo CSV. Verifique el archivo y actualice el código si es necesario.")

        # Verificar que exista CDR o CDRSUM
        if 'CDR' not in self.data.columns and 'CDRSUM' not in self.data.columns:
            raise KeyError("No se encontró ninguna columna 'CDR' ni 'CDRSUM' en el archivo CSV.")

        unique_labels = self.data['categoria_dx1'].unique()
        # print("Etiquetas únicas en el conjunto de datos:", unique_labels)

        # 3 clases: Cognitively normal, AD Dementia, Other/Uncertain dementia
        def map_to_3class(label):
            if label == 'Cognitively normal':
                return 'Cognitively normal'
            elif label == 'AD Dementia':
                return 'AD Dementia'
            elif label == 'Uncertain dementia' or label == 'Other dementia':
                return 'Other dementia'
            else:
                return None

        self.data['categoria_dx1'] = self.data['categoria_dx1'].apply(map_to_3class)
        # Solo las 3 clases
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Other dementia': 2
        }
        self.data = self.data[self.data['categoria_dx1'].isin(label_mapping.keys())].reset_index(drop=True)
        # Contar muestras por clase
        self.class_counts = self.data['categoria_dx1'].value_counts().to_dict()
        unique_labels = self.data['categoria_dx1'].unique()
        mapped_labels = [label_mapping[label] for label in unique_labels if label in label_mapping]
        if not MultimodalDataset.printed_info:
            print("Muestras por clase (3 clases):")
            for clase, count in self.class_counts.items():
                print(f"  {clase}: {count}")
            print("Etiquetas mapeadas:", mapped_labels)
            MultimodalDataset.printed_info = True
        if any(label < 0 or label >= len(label_mapping) for label in mapped_labels):
            raise ValueError(f"Se encontraron etiquetas fuera de rango. Asegúrese de que todas las etiquetas estén en el rango [0, {len(label_mapping) - 1}].")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        # --- MRI ignorado, solo tabular ---
        # subdirs = [os.path.join(self.img_dir, d) for d in os.listdir(self.img_dir) if os.path.isdir(os.path.join(self.img_dir, d))]
        # img_path = None
        # for subdir in subdirs:
        #     possible_files = glob.glob(os.path.join(subdir, f"{row['OASISID']}*slice*.png"))
        #     if possible_files:
        #         img_path = possible_files[0]
        #         break
        # if img_path is None:
        #     raise FileNotFoundError(f"No se encontró ninguna imagen para OASISID: {row['OASISID']} en los subdirectorios de {self.img_dir}.")
        # image = Image.open(img_path).convert('RGB')

        # Usar el mapeo de 3 clases
        label_mapping = {
            'Cognitively normal': 0,
            'AD Dementia': 1,
            'Other dementia': 2
        }
        label = label_mapping[row['categoria_dx1']]
        label = torch.tensor(label, dtype=torch.long)

        # Variables tabulares a usar
        tabular_vars = [
            'age at visit', 'MMSE', 'memory', 'orient', 'judgment', 'commun',
            'homehobb', 'perscare', 'CDRSUM', 'CDRTOT',
            # FAQ explicit columns
            'BILLS', 'TAXES', 'SHOPPING', 'GAMES', 'STOVE', 'MEALPREP', 'EVENTS', 'PAYATTN', 'REMDATES', 'TRAVEL',
            # NPI-Q explicit columns
            'DEL', 'DELSEV', 'HALL', 'HALLSEV', 'AGIT', 'AGITSEV', 'DEPD', 'DEPDSEV',
            'ANX', 'ANXSEV', 'ELAT', 'ELATSEV', 'APA', 'APASEV', 'DISN', 'DISNSEV',
            'IRR', 'IRRSEV', 'MOT', 'MOTSEV', 'NITE', 'NITESEV', 'APP', 'APPSEV',
            # D1 Diagnóstico Clínico Global
            'NORMCOG', 'DEMENTED', 'MCIAMEM', 'MCIAPLUS', 'PROBAD', 'POSSAD',
            'DLB', 'VASC', 'FTD', 'PSP', 'CORT', 'PRION', 'DEP', 'OTHPSY', 'PARK', 'STROKE'
        ]
        tabular_values = []
        for var in tabular_vars:
            if var in self.data.columns:
                val = row[var]
                # Si hay NaN, poner 0.0
                if pd.isna(val):
                    val = 0.0
                tabular_values.append(float(val))
            else:
                tabular_values.append(0.0)
        tabular = torch.tensor(tabular_values, dtype=torch.float32)
        return tabular, label

# Definir la red neuronal



# Modelo multimodal: imagen (CNN) + tabular (CDR + Centiloid)

# MLP para datos tabulares
class TabularMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(TabularMLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.mlp(x)

# CNN 1D para datos tabulares (mantener opción)
class TabularCNN1D(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(TabularCNN1D, self).__init__()
        self.cnn1d = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: [batch, input_dim] -> [batch, 1, input_dim]
        x = x.unsqueeze(1)
        x_feat = self.cnn1d(x)
        x_feat = x_feat.view(x_feat.size(0), -1)
        return self.fc(x_feat)

# Hiperparámetros
batch_size = 32  # Tamaño del lote
learning_rate = 0.001  # Tasa de aprendizaje
num_epochs = 100  # Número de épocas (ahora 100)
num_classes = 3  # Número de clases (ahora solo 3)


train_transform = transforms.Compose([
    transforms.Resize((132, 132)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

eval_transform = transforms.Compose([
    transforms.Resize((132, 132)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Cargar los conjuntos de datos



# Integrar Centiloid


csv_path = "/home/armada/Documents/Multimodaldataset/match_mri_cdr_unicos_20250603.csv"
csv_path_centiloid = "/home/armada/Documents/Multimodaldataset/centiloid_emparejado_solo_ids_comunes.csv"
img_dir = "/home/armada/Documents/Multimodaldataset/imgz"
faq_path = "/home/armada/Documents/scans/UDSb7-Form_B7__Functional_Assessment___FAQ/resources/csv/files/OASIS3_UDSb7_faq_fas.csv"
npiq_path = "/home/armada/Documents/scans/UDSb5-Form_B5__Behavioral_Assessment__NPI_Q/resources/csv/files/OASIS3_UDSb5_npiq.csv"
d1diag_path = "/home/armada/Documents/scans/UDSd1-Form_D1__Clinician_Diagnosis___Cognitive_Status_and_Dementia/resources/csv/files/OASIS3_UDSd1_diagnoses.csv"
# Dataset completo solo para split
dataset_full = MultimodalDataset(csv_path, img_dir, transform=None, centiloid_csv=csv_path_centiloid, faq_csv=faq_path, npiq_csv=npiq_path, d1diag_csv=d1diag_path)


# Dividir el conjunto de datos en entrenamiento, validación y prueba
total_samples = len(dataset_full)
train_size = int(0.70 * total_samples)
val_size = int(0.15 * total_samples)
test_size = total_samples - train_size - val_size

train_indices, val_indices, test_indices = torch.utils.data.random_split(
    range(total_samples), [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))


 # Crear datasets con transformaciones específicas y balanceo manual
full_train_dataset = MultimodalDataset(csv_path, img_dir, transform=train_transform, centiloid_csv=csv_path_centiloid, faq_csv=faq_path, npiq_csv=npiq_path, d1diag_csv=d1diag_path)
train_labels_all = [full_train_dataset[i][1].item() for i in train_indices]

# Indices por clase
from collections import defaultdict
class_indices = defaultdict(list)
for idx, label in zip(train_indices, train_labels_all):
    class_indices[label].append(idx)



# Definir el número objetivo por clase (ajustado por usuario)
target_counts = {0: 127, 1: 127, 2: 127}  # Balance manual: 127 muestras por clase

# Seleccionar aleatoriamente los índices para las clases a reducir
import random
random.seed(42)
balanced_indices = []
for label in [0, 1, 2]:
    indices = class_indices[label]
    if len(indices) > target_counts[label]:
        indices = random.sample(indices, target_counts[label])
    elif len(indices) < target_counts[label]:
        extra_indices = random.choices(indices, k=target_counts[label] - len(indices))
        indices = indices + extra_indices
    balanced_indices.extend(indices)

train_dataset = torch.utils.data.Subset(full_train_dataset, balanced_indices)
val_dataset = torch.utils.data.Subset(MultimodalDataset(csv_path, img_dir, transform=eval_transform, centiloid_csv=csv_path_centiloid, faq_csv=faq_path, npiq_csv=npiq_path, d1diag_csv=d1diag_path), val_indices)
test_dataset = torch.utils.data.Subset(MultimodalDataset(csv_path, img_dir, transform=eval_transform, centiloid_csv=csv_path_centiloid, faq_csv=faq_path, npiq_csv=npiq_path, d1diag_csv=d1diag_path), test_indices)


# Crear DataLoaders para cada subconjunto
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"\nTamaño de train_dataset: {len(train_dataset)}")
print(f"Tamaño de balanced_indices: {len(balanced_indices)}")
if len(train_dataset) == 0:
    raise ValueError("El DataLoader de entrenamiento está vacío. Verifique el balanceo de clases y los índices seleccionados.")

from collections import Counter
train_labels = []
for i in range(len(train_dataset)):
    tabular, label = train_dataset[i]
    train_labels.append(label.item())
class_names = ['Cognitively normal', 'AD Dementia', 'Other dementia']
counts = Counter(train_labels)
print(f"\nDistribución final de muestras por clase en el set de entrenamiento:")
for idx, name in enumerate(class_names):
    print(f"  {name}: {counts.get(idx, 0)}")
print(f"\n[LOG] Cantidad total de muestras procesadas en la CNN tabular: {len(train_dataset)}")

# Funciones de entrenamiento y evaluación con métricas y registro
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    all_probs = []

    loader_tqdm = tqdm(loader, desc="Entrenando (train)", leave=False)
    for tabular, labels in loader_tqdm:
        tabular, labels = tabular.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(tabular)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * tabular.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
        all_probs.extend(probs)

    epoch_loss = running_loss / total if total > 0 else float('nan')
    epoch_acc = correct / total if total > 0 else float('nan')
    try:
        auc_train = roc_auc_score(np.array(all_labels), np.array(all_probs), multi_class='ovr', average='macro')
    except Exception as e:
        print(f"[ADVERTENCIA] No se pudo calcular AUC de entrenamiento: {e}")
        print(f"Shape all_labels: {np.array(all_labels).shape}, Shape all_probs: {np.array(all_probs).shape}")
        auc_train = float('nan')
    return epoch_loss, epoch_acc, auc_train

def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct_val = 0
    total_val = 0
    all_preds = []
    all_labels = []
    all_probs = []

    loader_tqdm = tqdm(loader, desc="Evaluando (val)", leave=False)
    with torch.no_grad():
        for tabular, labels in loader_tqdm:
            tabular, labels = tabular.to(device), labels.to(device)
            outputs = model(tabular)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * tabular.size(0)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
            all_probs.extend(probs)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

    if total_val == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')

    val_loss /= total_val
    val_acc = correct_val / total_val
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    sens = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    try:
        auc_val = roc_auc_score(np.array(all_labels), np.array(all_probs), multi_class='ovr', average='macro')
    except:
        auc_val = float('nan')
    return val_loss, val_acc, prec, sens, auc_val, len(all_labels)

# Bucle principal de entrenamiento con registro
if __name__ == "__main__":
    device = torch.device("cpu")
    print("Entrenamiento forzado en CPU.")
    # Determinar input_dim automáticamente
    sample_tabular, _ = train_dataset[0]
    input_dim = sample_tabular.shape[0]
    # Alternar entre MLP y CNN1D
    use_mlp = True  # Cambia a False para usar CNN1D
    if use_mlp:
        print("Usando arquitectura MLP para datos tabulares.")
        model = TabularMLP(input_dim=input_dim, num_classes=num_classes).to(device)
    else:
        print("Usando arquitectura CNN 1D para datos tabulares.")
        model = TabularCNN1D(input_dim=input_dim, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    train_aucs, val_aucs = [], []
    precs, senss = [], []

    start_time = time.time()


    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        train_loss, train_acc, train_auc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, prec, sens, val_auc, _ = eval_one_epoch(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        train_aucs.append(train_auc)
        val_aucs.append(val_auc)
        precs.append(prec)
        senss.append(sens)

        avg_train_loss = round(np.mean(train_losses), 6) if train_losses else float('nan')
        avg_val_loss = round(np.mean(val_losses), 6) if val_losses else float('nan')
        avg_accuracy = round(np.mean(train_accs), 6) if train_accs else float('nan')
        avg_precision = round(np.mean(precs), 6) if precs else float('nan')
        avg_sensitivity = round(np.mean(senss), 6) if senss else float('nan')
        avg_spec = round(np.mean([s for s in senss if s is not None]), 6) if senss else 'N/A'
        avg_auc = round(np.mean([auc for auc in val_aucs if not np.isnan(auc)]), 6) if val_aucs else float('nan')

        print(f"Epoch {epoch + 1}: Precision = {prec:.6f}")
        print(f"  Avg Train Loss: {avg_train_loss} | Avg Val Loss: {avg_val_loss} | Avg Accuracy: {avg_accuracy} | Avg Precision: {avg_precision} | Avg Sensitivity: {avg_sensitivity} | Avg Specificity: {avg_spec} | Avg AUC: {avg_auc}")

    # Guardar métricas en Excel
    import pandas as pd
    # Guardar solo el promedio de todas las métricas en el Excel
    import pandas as pd
    avg_metrics = {
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'num_classes': num_classes,
        'avg_train_loss': avg_train_loss,
        'avg_val_loss': avg_val_loss,
        'avg_train_acc': avg_accuracy,
        'avg_val_acc': round(np.mean(val_accs), 6) if val_accs else float('nan'),
        'avg_train_auc': round(np.mean([auc for auc in train_aucs if not np.isnan(auc)]), 6) if train_aucs else float('nan'),
        'avg_val_auc': avg_auc,
        'avg_precision': avg_precision,
        'avg_sensitivity': avg_sensitivity,
        'avg_specificity': avg_spec
    }
    avg_metrics_df = pd.DataFrame([avg_metrics])
    import os
    excel_path = 'training_log_multimodalJUNV2.xlsx'
    if os.path.exists(excel_path):
        # Si el archivo existe, leer y agregar la nueva fila
        old_df = pd.read_excel(excel_path)
        new_df = pd.concat([old_df, avg_metrics_df], ignore_index=True)
        new_df.to_excel(excel_path, index=False)
    else:
        avg_metrics_df.to_excel(excel_path, index=False)
    print("\n[LOG] Resultado agregado al log en training_log_multimodalJUNV2.xlsx (no se sobrescribe)")

    # Matriz de confusión en el set de validación
    print("\nMatriz de confusión en el set de validación:")
    all_preds = []
    all_labels = []
    model.eval()
    with torch.no_grad():
        for tabular, labels in val_loader:
            tabular = tabular.to(device)
            outputs = model(tabular)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    cm = confusion_matrix(all_labels, all_preds)
    print("\nMatriz de confusión (Validación) - formato texto:")
    print("\t" + "\t".join(class_names))
    for i, row in enumerate(cm):
        print(f"{class_names[i]}\t" + "\t".join(str(x) for x in row))
    # Visualización gráfica
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.title('Matriz de confusión (Validación)')
    plt.tight_layout()
    plt.show()