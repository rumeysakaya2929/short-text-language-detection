import pandas as pd

# Ham kısa metinleri yükle
df = pd.read_csv("data/kisa_metinler_ham.csv")

print("Temizleme öncesi:", len(df))

# Metinleri normalize et
df["kontrol"] = (
    df["sentence"]
    .astype(str)
    .str.casefold()
    .str.split()
    .str.join(" ")
)

# Farklı dillerde bulunan metinleri belirle
dil_sayisi = df.groupby("kontrol")["lang"].nunique()

belirsiz = set(
    dil_sayisi[dil_sayisi > 1].index
)

# Belirsiz metinleri çıkar
df = df[~df["kontrol"].isin(belirsiz)].copy()

print("Belirsiz metinler çıkarıldı:", len(df))

# Aynı metnin tekrarlarını kaldır
# Aynı metin birden fazla split'te varsa
# öncelik test, ardından dev, ardından train
oncelik = {
    "test": 0,
    "dev": 1,
    "train": 2
}

df["oncelik"] = df["split"].map(oncelik)

df = df.sort_values("oncelik")

df = df.drop_duplicates(
    subset=["kontrol"],
    keep="first"
)

# Yardımcı sütunları kaldır
df = df.drop(columns=["kontrol", "oncelik"])

# Yeni dosyayı kaydet
df.to_csv(
    "data/kisa_metinler_temiz.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nTemizleme sonrası:", len(df))

print("\nDil ve veri ayrımı:")
print(pd.crosstab(df["lang"], df["split"]))

print("\nTemiz veri kaydedildi!")