import pandas as pd

# Temiz kısa metinler
df = pd.read_csv("data/kisa_metinler_temiz.csv")

# Sadece eğitim verisi
train = df[df["split"] == "train"].copy()

# Her dilden 1400 örnek seç
diller = ["tr", "az", "en", "de", "es", "pt"]

parcalar = []

for dil in diller:
    veri = train[train["lang"] == dil]

    secilen = veri.sample(
        n=1400,
        random_state=42
    )

    parcalar.append(secilen)

# Dengeli kısa metinler
dengeli = pd.concat(
    parcalar,
    ignore_index=True
)

# Dosyayı kaydet
dengeli.to_csv(
    "data/dengeli_kisa_train.csv",
    index=False,
    encoding="utf-8-sig"
)

print("DENGELİ KISA METİN EĞİTİM SETİ")

print("\nDil dağılımı:")
print(dengeli["lang"].value_counts())

print("\nToplam kısa metin:", len(dengeli))

print("\nKelime sayısı dağılımı:")
print(dengeli["kelime_sayisi"].value_counts())