import pandas as pd
import joblib

from sklearn.metrics import accuracy_score

# Temiz doğrulama verisi
df = pd.read_csv("data/dev_temiz.csv")

# Modelleri yükle
karakter = joblib.load("models/karakter_modeli.pkl")
kelime = joblib.load("models/kelime_modeli.pkl")

# Metin uzunluklarını hesapla
df["kelime_sayisi"] = df["sentence"].str.split().str.len()

# Tahminler
df["karakter_tahmin"] = karakter.predict(df["sentence"])
df["kelime_tahmin"] = kelime.predict(df["sentence"])

# Uzunluk grupları
def grup_belirle(sayi):
    if sayi <= 5:
        return "3-5 kelime"
    elif sayi <= 10:
        return "6-10 kelime"
    else:
        return "11-15 kelime"

df["uzunluk_grubu"] = df["kelime_sayisi"].apply(grup_belirle)

# Sonuçları hesapla
sonuclar = []

for grup in ["3-5 kelime", "6-10 kelime", "11-15 kelime"]:

    veri = df[df["uzunluk_grubu"] == grup]

    karakter_basari = accuracy_score(
        veri["lang"],
        veri["karakter_tahmin"]
    ) * 100

    kelime_basari = accuracy_score(
        veri["lang"],
        veri["kelime_tahmin"]
    ) * 100

    sonuclar.append({
        "Metin uzunluğu": grup,
        "Metin sayısı": len(veri),
        "Karakter Accuracy (%)": round(karakter_basari, 2),
        "Kelime Accuracy (%)": round(kelime_basari, 2)
    })

tablo = pd.DataFrame(sonuclar)

print("\nMETİN UZUNLUĞUNA GÖRE BAŞARI\n")
print(tablo.to_string(index=False))

# CSV olarak kaydet
tablo.to_csv(
    "data/metin_uzunluk_analizi.csv",
    index=False,
    encoding="utf-8-sig"
)