import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from text_processing import preprocess_text

MODEL_NAME = "DeepPavlov/rubert-base-cased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 256


class RuBertClassifier(nn.Module):
    def __init__(self, model_name=MODEL_NAME, dropout=0.2):
        super(RuBertClassifier, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        cls_embedding = self.dropout(cls_embedding)
        logits = self.classifier(cls_embedding)
        probability = self.sigmoid(logits)
        return probability.squeeze()


class RuBertPredictor:
    def __init__(self, model_path=None):
        self.device = DEVICE
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = RuBertClassifier().to(self.device)

        if model_path:
            checkpoint = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"  Эпоха: {checkpoint.get('epoch', '?')}")
                print(f"  Accuracy: {checkpoint.get('accuracy', '?'):.4f}")
                print(f"  F1: {checkpoint.get('f1', '?'):.4f}")
            else:
                self.model.load_state_dict(checkpoint)

        self.model.eval()

    def predict(self, text, preprocess=True):
        if preprocess:
            text = preprocess_text(text, do_lemmatize=True)

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            probability = self.model(input_ids, attention_mask)

        return probability.item()


if __name__ == "__main__":
    print(f"Используемое устройство: {DEVICE}")
    predictor = RuBertPredictor(model_path="models/rubert_fake_detector_best.pth")
    test_texts = [
        "Сегодня в Москве солнечная погода, температура +20 градусов.",
        "Убийца главы МВД Дагестана получил 87 лет."
    ]

    for text in test_texts:
        prob = predictor.predict(text)
        print(f"Текст: {text[:50]}...")
        print(f"Вероятность фейка: {prob:.2%}")
        print("-" * 50)