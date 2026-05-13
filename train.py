import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import numpy as np
from tqdm import tqdm
import os
import warnings
warnings.filterwarnings('ignore')

from model import RuBertClassifier
from text_processing import preprocess_text

MODEL_NAME = "DeepPavlov/rubert-base-cased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 256 
BATCH_SIZE = 8 
EPOCHS = 5
LEARNING_RATE = 1.5e-5
WEIGHT_DECAY = 0.01
DROPOUT = 0.2
MODEL_SAVE_PATH = "models/rubert_fake_detector_best.pth"

DATA_DIR = "data"
TRAIN_PATH = os.path.join(DATA_DIR, "train.json")
VAL_PATH = os.path.join(DATA_DIR, "validation.json")
TEST_PATH = os.path.join(DATA_DIR, "test.json")


def load_json_lines(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


class RuFactsDataset(Dataset):
    def __init__(self, data, tokenizer, max_len, has_labels=True):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.has_labels = has_labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        text = item.get('claim', '')
        if not text:
            text = item.get('evidence', '')
        
        text = preprocess_text(text, do_lemmatize=True)
        
        if self.has_labels:
            label = item.get('label', 0)
            label = float(label)
        else:
            label = 0.0

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.float32)
        }


def train_epoch(model, dataloader, optimizer, scheduler, criterion):
    model.train()
    total_loss = 0
    predictions = []
    targets = []

    for batch in tqdm(dataloader, desc="Training"):
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['label'].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        predictions.extend(outputs.detach().cpu().numpy())
        targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    return avg_loss, predictions, targets


def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluation"):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            predictions.extend(outputs.cpu().numpy())
            targets.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    return avg_loss, predictions, targets


def calculate_metrics(predictions, targets, threshold=0.5):
    predictions = np.array(predictions)
    targets = np.array(targets)
    binary_preds = (predictions >= threshold).astype(int)
    
    accuracy = accuracy_score(targets, binary_preds)
    f1 = f1_score(targets, binary_preds, zero_division=0)

    try:
        auc = roc_auc_score(targets, predictions)
    except:
        auc = 0.0

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'auc': auc,
        'predictions': predictions,
        'targets': targets
    }


def main():
    if not os.path.exists(TRAIN_PATH):
        print(f"Ошибка: файл {TRAIN_PATH} не найден!")
        return
    
    train_data = load_json_lines(TRAIN_PATH)
    val_data = load_json_lines(VAL_PATH)
    
    train_labels = [item.get('label', -1) for item in train_data]
    val_labels = [item.get('label', -1) for item in val_data]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = RuBertClassifier(model_name=MODEL_NAME, dropout=DROPOUT).to(DEVICE)

    train_dataset = RuFactsDataset(train_data, tokenizer, MAX_LEN, has_labels=True)
    val_dataset = RuFactsDataset(val_data, tokenizer, MAX_LEN, has_labels=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    criterion = nn.BCELoss()

    best_accuracy = 0
    best_f1 = 0
    history = []

    for epoch in range(EPOCHS):
        print(f"\n Эпоха {epoch + 1}/{EPOCHS}")

        train_loss, train_preds, train_targets = train_epoch(model, train_loader, optimizer, scheduler, criterion)
        train_metrics = calculate_metrics(train_preds, train_targets)

        val_loss, val_preds, val_targets = evaluate(model, val_loader, criterion)
        val_metrics = calculate_metrics(val_preds, val_targets)

        print(f"Train Loss: {train_loss:.4f}, Accuracy: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1_score']:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Accuracy: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1_score']:.4f}, AUC: {val_metrics['auc']:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_accuracy': train_metrics['accuracy'],
            'val_loss': val_loss,
            'val_accuracy': val_metrics['accuracy'],
            'val_f1': val_metrics['f1_score'],
            'val_auc': val_metrics['auc']
        })

        if val_metrics['accuracy'] > best_accuracy:
            best_accuracy = val_metrics['accuracy']
            best_f1 = val_metrics['f1_score']
            os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'accuracy': best_accuracy,
                'f1': best_f1,
                'epoch': epoch + 1,
                'history': history
            }, MODEL_SAVE_PATH)
            print(f"Сохранена лучшая модель (accuracy: {best_accuracy:.4f}, f1: {best_f1:.4f})")

    print(f"\nЛучшая точность на валидации: {best_accuracy:.4f} (F1: {best_f1:.4f})")
    
    history_path = os.path.join(os.path.dirname(MODEL_SAVE_PATH), "training_history.json")
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()