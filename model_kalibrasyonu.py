
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score

# Uzun eğitim metinleri
uzun = pd.read_csv("data/train_temiz.csv")
uzun = uzun[["sentence", "lang"]].copy()
uzun["grup"] = "uzun"

# Kısa eğitim metinleri
kisa = pd.read_csv("data/kisa_metinler_temiz.csv")

kisa_train = kisa[kisa["split"] == "train"].copy()
kisa_train = kisa_train[["sentence", "lang"]]
kisa_train["grup"] = "kisa"

# Eğitim verilerini birleştir
train = pd.concat(
    [uzun, kisa_train],
    ignore_index=True
)

train = train.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Örnek ağırlıkları
grup_sayilari = train.groupby(
    ["grup", "lang"]
)["lang"].transform("count")

grup_toplamlari = train.groupby(
    "grup"
)["lang"].transform("count")

agirliklar = grup_toplamlari / (6 * grup_sayilari)

# Doğrulama verileri
kisa_dev = kisa[kisa["split"] == "dev"].copy()
uzun_dev = pd.read_csv("data/dev_temiz.csv")

# Temel model
temel_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 5),
        max_features=100000,
        lowercase=True
    )),
    ("classifier", LinearSVC(
        C=1,
        max_iter=10000,
        random_state=42
    ))
])

# Örnek ağırlıklarını destekleyen yapı
from sklearn import set_config

set_config(enable_metadata_routing=True)

temel_model.named_steps[
    "classifier"
].set_fit_request(sample_weight=True)

# Olasılık kalibrasyonu
model = CalibratedClassifierCV(
    estimator=temel_model,
    method="sigmoid",
    cv=3,
    ensemble=False
)

print("Kalibrasyonlu SVM modeli eğitiliyor...")

model.fit(
    train["sentence"],
    train["lang"],
    sample_weight=agirliklar.to_numpy()
)

print("Eğitim tamamlandı!")

# Doğrulama sonuçları
for ad, veri in [
    ("1-2 KELİMELİK METİNLER", kisa_dev),
    ("3-15 KELİMELİK METİNLER", uzun_dev)
]:

    tahmin = model.predict(veri["sentence"])

    accuracy = accuracy_score(
        veri["lang"], tahmin
    )

    f1 = f1_score(
        veri["lang"],
        tahmin,
        average="macro"
    )

    print(f"\n{ad}")
    print(f"Accuracy: %{accuracy * 100:.2f}")
    print(f"Macro F1: %{f1 * 100:.2f}")

# Modeli kaydet
joblib.dump(
    model,
    "models/kalibre_svm_modeli.pkl"
)

print("\nKalibrasyonlu model kaydedildi!")

# Örnek tahminler
ornekler = [
    "Merhaba",
    "Guten Morgen",
    "Good morning",
    "Buenos días",
    "Bom dia",
    "Sabahınız xeyir"
]

print("\nÖRNEK TAHMİNLER")

for metin in ornekler:

    olasiliklar = model.predict_proba([metin])[0]

    sonuc = sorted(
        zip(model.classes_, olasiliklar),
        key=lambda x: x[1],
        reverse=True
    )

    print(f"\nMetin: {metin}")
    print(f"Tahmin: {sonuc[0][0]}")
    print(f"Güven: %{sonuc[0][1] * 100:.2f}")
