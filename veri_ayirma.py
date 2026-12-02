import pandas as pd
from pathlib import Path

# Temizlenmiş veri setini oku
df = pd.read_csv("data/temiz_veri.csv")

# Eğitim, doğrulama ve test verilerini ayır
train = df[df["split"] == "train"].copy()
dev = df[df["split"] == "dev"].copy()
test = df[df["split"] == "test"].copy()

# Gereken sütunları seç
sutunlar = ["sentence", "lang"]

train = train[sutunlar]
dev = dev[sutunlar]
test = test[sutunlar]

# Kayıt klasörü
Path("data").mkdir(exist_ok=True)

# Dosyaları kaydet
train.to_csv("data/train.csv", index=False, encoding="utf-8-sig")
dev.to_csv("data/dev.csv", index=False, encoding="utf-8-sig")
test.to_csv("data/test.csv", index=False, encoding="utf-8-sig")

# Sonuçları göster
print("Eğitim verisi:", len(train))
print("Doğrulama verisi:", len(dev))
print("Test verisi:", len(test))

print("\nEğitim verisindeki dil dağılımı:")
print(train["lang"].value_counts())

print("\nToplam:", len(train) + len(dev) + len(test))