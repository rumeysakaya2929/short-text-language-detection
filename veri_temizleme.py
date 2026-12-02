import pandas as pd

# Veri setini oku
df = pd.read_csv("data/secili_diller.csv")

print("Temizleme öncesi toplam:", len(df))

# Eksik verileri temizle
df = df.dropna(subset=["sentence", "lang"])

# Boşlukları düzenle
df["sentence"] = df["sentence"].str.strip()

# Boş metinleri çıkar
df = df[df["sentence"] != ""]

# Aynı dilde tekrarlanan metinleri kaldır
df = df.drop_duplicates(subset=["sentence", "lang"])

# Metin uzunluklarını hesapla
df["kelime_sayisi"] = df["sentence"].str.split().str.len()

# 3-15 kelimelik metinleri tut
df = df[
    (df["kelime_sayisi"] >= 3) &
    (df["kelime_sayisi"] <= 15)
]

print("\nTemizleme sonrası toplam:", len(df))

print("\nDil başına metin sayısı:")
print(df["lang"].value_counts())

print("\nEğitim/test ayrımı:")
print(pd.crosstab(df["lang"], df["split"]))

# Temizlenmiş veriyi kaydet
df.to_csv(
    "data/temiz_veri.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nTemiz veri kaydedildi!")