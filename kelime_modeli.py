import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Verileri yükle
train = pd.read_csv("data/train_temiz.csv")
dev = pd.read_csv("data/dev_temiz.csv")

X_train = train["sentence"]
y_train = train["lang"]

X_dev = dev["sentence"]
y_dev = dev["lang"]

print("Kelime n-gram modeli eğitiliyor...")

# Kelime tabanlı TF-IDF modeli
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=100000,
        lowercase=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Modeli eğit
model.fit(X_train, y_train)

print("Model eğitimi tamamlandı!")

# Doğrulama tahminleri
tahminler = model.predict(X_dev)

accuracy = accuracy_score(y_dev, tahminler)
f1 = f1_score(y_dev, tahminler, average="macro")

print("\nKELİME MODELİ SONUÇLARI")
print(f"Accuracy: %{accuracy * 100:.2f}")
print(f"Macro F1: %{f1 * 100:.2f}")

# Modeli kaydet
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/kelime_modeli.pkl")

print("\nKelime modeli kaydedildi!")