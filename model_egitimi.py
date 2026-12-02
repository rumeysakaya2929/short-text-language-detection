import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

# Eğitim ve doğrulama verilerini oku
train = pd.read_csv("data/train.csv")
dev = pd.read_csv("data/dev.csv")

X_train = train["sentence"]
y_train = train["lang"]

X_dev = dev["sentence"]
y_dev = dev["lang"]

print("Model eğitimi başlıyor...")

# Karakter n-gram tabanlı model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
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

# Doğrulama verisinde tahmin yap
tahminler = model.predict(X_dev)

accuracy = accuracy_score(y_dev, tahminler)
f1 = f1_score(y_dev, tahminler, average="macro")

print("\nDOĞRULAMA SONUÇLARI")
print(f"Accuracy: %{accuracy * 100:.2f}")
print(f"Macro F1: %{f1 * 100:.2f}")

# Modeli kaydet
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/karakter_modeli.pkl")

print("\nModel kaydedildi!")