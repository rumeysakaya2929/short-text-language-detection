import pandas as pd
import joblib

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score
)

# Temiz doğrulama verisini oku
dev = pd.read_csv("data/dev_temiz.csv")

X = dev["sentence"]
y = dev["lang"]

# İki modeli yükle
karakter = joblib.load("models/karakter_modeli.pkl")
kelime = joblib.load("models/kelime_modeli.pkl")

# Tahminleri oluştur
karakter_tahmin = karakter.predict(X)
kelime_tahmin = kelime.predict(X)

# Dil bazında raporlar
rapor_karakter = classification_report(
    y, karakter_tahmin,
    output_dict=True,
    zero_division=0
)

rapor_kelime = classification_report(
    y, kelime_tahmin,
    output_dict=True,
    zero_division=0
)

diller = ["tr", "az", "en", "de", "es", "pt"]

sonuclar = []

for dil in diller:
    sonuclar.append({
        "Dil": dil,
        "Karakter F1 (%)": round(
            rapor_karakter[dil]["f1-score"] * 100, 2
        ),
        "Kelime F1 (%)": round(
            rapor_kelime[dil]["f1-score"] * 100, 2
        )
    })

tablo = pd.DataFrame(sonuclar)

tablo["Fark"] = (
    tablo["Karakter F1 (%)"] -
    tablo["Kelime F1 (%)"]
).round(2)

print("\nDİL BAZINDA MODEL KARŞILAŞTIRMASI\n")
print(tablo.to_string(index=False))

print("\nGENEL KARŞILAŞTIRMA\n")

for ad, tahmin in [
    ("Karakter", karakter_tahmin),
    ("Kelime", kelime_tahmin)
]:
    print(
        f"{ad}: "
        f"Accuracy %{accuracy_score(y, tahmin)*100:.2f} | "
        f"Macro F1 %{f1_score(y, tahmin, average='macro')*100:.2f}"
    )

print("\nYANLIŞ TAHMİN SAYILARI")

print("Karakter:", (y != karakter_tahmin).sum())
print("Kelime:", (y != kelime_tahmin).sum())

# Sonuçları kaydet
tablo.to_csv(
    "data/model_karsilastirma.csv",
    index=False,
    encoding="utf-8-sig"
)