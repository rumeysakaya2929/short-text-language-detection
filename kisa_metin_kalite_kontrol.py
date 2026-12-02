import pandas as pd

# Kısa metinleri yükle
df = pd.read_csv("data/kisa_metinler_ham.csv")

# Karşılaştırma için metinleri normalize et
df["kontrol"] = (
    df["sentence"]
    .astype(str)
    .str.casefold()
    .str.split()
    .str.join(" ")
)

# 1. Tekrarlanan metinler
tekrar = df.duplicated(subset=["kontrol"]).sum()

print("TOPLAM METİN:", len(df))
print("Tekrarlanan satır sayısı:", tekrar)

# 2. Farklı dillerde bulunan aynı metinler
dil_sayisi = df.groupby("kontrol")["lang"].nunique()

ortak_metinler = dil_sayisi[dil_sayisi > 1].index

print("\nBirden fazla dilde bulunan farklı metin sayısı:",
      len(ortak_metinler))

ortak_df = df[df["kontrol"].isin(ortak_metinler)]

print("\nFarklı dillerde bulunan ilk 20 örnek:")

print(
    ortak_df[["sentence", "lang"]]
    .drop_duplicates()
    .head(20)
    .to_string(index=False)
)

# 3. Eğitim/doğrulama/test çakışmaları
train = set(df[df["split"] == "train"]["kontrol"])
dev = set(df[df["split"] == "dev"]["kontrol"])
test = set(df[df["split"] == "test"]["kontrol"])

print("\nVERİ BÖLÜMLERİ ARASINDAKİ ÇAKIŞMALAR")

print("Train - Dev:", len(train & dev))
print("Train - Test:", len(train & test))
print("Dev - Test:", len(dev & test))

# 4. Mevcut 3-15 kelimelik veriyle çakışma
eski = pd.read_csv("data/temiz_veri.csv")

eski_metinler = set(
    eski["sentence"]
    .astype(str)
    .str.casefold()
    .str.split()
    .str.join(" ")
)

print("\nMevcut veri setiyle ortak metin:",
      len(set(df["kontrol"]) & eski_metinler))