import pandas as pd

diller = ["tr", "az", "en", "de", "es", "pt"]
parcalar = []

# Büyük veri setini parça parça oku
for parca in pd.read_csv(
    "data/mcv_text_lid.tsv",
    sep="\t",
    usecols=["sentence", "lang", "split"],
    chunksize=100000
):

    # Yalnızca seçilen diller
    parca = parca[
        parca["lang"].isin(diller)
    ].copy()

    # Eksik değerleri kaldır
    parca = parca.dropna(
        subset=["sentence", "lang", "split"]
    )

    # Metinleri düzenle
    parca["sentence"] = (
        parca["sentence"].astype(str).str.strip()
    )

    # Kelime sayılarını hesapla
    parca["kelime_sayisi"] = (
        parca["sentence"].str.split().str.len()
    )

    # Yalnızca 1-2 kelimelik metinleri seç
    parca = parca[
        parca["kelime_sayisi"].isin([1, 2])
    ]

    parcalar.append(
        parca[["sentence", "lang", "split", "kelime_sayisi"]]
    )

# Tüm parçaları birleştir
df = pd.concat(parcalar, ignore_index=True)

# Dosyayı kaydet
df.to_csv(
    "data/kisa_metinler_ham.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Toplam kısa metin:", len(df))

print("\nDil dağılımı:")
print(df["lang"].value_counts())

print("\nDosya kaydedildi: data/kisa_metinler_ham.csv")