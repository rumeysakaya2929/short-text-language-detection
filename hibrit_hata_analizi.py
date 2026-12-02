
import pandas as pd

from pathlib import Path

data_yolu = Path(__file__).parent / "data"

df = pd.read_csv(
    data_yolu / "hibrit_dev_sonuclari.csv",
    keep_default_na=False
)

sutunlar = [
    "metin",
    "gercek_dil",
    "svm_tahmini",
    "hibrit_tahmini",
    "adaylar",
    "yontem"
]


def goster(baslik, veri, limit=30):

    print("\n" + "=" * 65)
    print(baslik)
    print("=" * 65)

    print("Toplam:", len(veri))

    if not veri.empty:

        print(
            veri[sutunlar]
            .head(limit)
            .to_string(index=False)
        )


# 1. Hibrit sistemin düzelttiği hatalar

duzeltilen = df[
    (df["svm_tahmini"] != df["gercek_dil"]) &
    (df["hibrit_tahmini"] == df["gercek_dil"])
]

goster(
    "DÜZELTİLEN SVM HATALARI",
    duzeltilen,
    40
)


# 2. Hibrit sistemin oluşturduğu yeni hatalar

yeni_hatalar = df[
    (df["svm_tahmini"] == df["gercek_dil"]) &
    (df["hibrit_tahmini"] != df["gercek_dil"]) &
    (df["hibrit_tahmini"] != "belirsiz")
]

goster(
    "HİBRİT SİSTEMİN OLUŞTURDUĞU YENİ HATALAR",
    yeni_hatalar,
    30
)


# 3. Doğru tahminden belirsizliğe dönüşenler

belirsizlesen = df[
    (df["svm_tahmini"] == df["gercek_dil"]) &
    (df["hibrit_tahmini"] == "belirsiz")
]

goster(
    "DOĞRU TAHMİNDEN BELİRSİZLİĞE DÖNÜŞENLER",
    belirsizlesen,
    70
)


# 4. Gerçek dilin adaylarda bulunmadığı metinler

belirsiz = df[
    df["hibrit_tahmini"] == "belirsiz"
].copy()

aday_hatalari = belirsiz[
    ~belirsiz.apply(
        lambda satir:
        satir["gercek_dil"] in
        satir["adaylar"].split(", "),
        axis=1
    )
]

goster(
    "GERÇEK DİLİN ADAYLARDA BULUNMADIĞI METİNLER",
    aday_hatalari,
    30
)


# 5. Kelime sayısı kontrolü

print("\n" + "=" * 65)
print("KELİME SAYISI KONTROLÜ")
print("=" * 65)

print(
    df["kelime_sayisi"]
    .value_counts()
    .sort_index()
    .to_string()
)

farkli = df[
    ~df["kelime_sayisi"].isin([1, 2])
]

print("\nBir veya iki kelime olmayan metinler:")

print("Toplam:", len(farkli))

print(
    farkli[
        ["metin", "kelime_sayisi", "gercek_dil"]
    ]
    .head(25)
    .to_string(index=False)
)


# 6. Dillere göre başarı karşılaştırması

print("\n" + "=" * 65)
print("DİLLERE GÖRE BAŞARI KARŞILAŞTIRMASI")
print("=" * 65)

for dil, grup in df.groupby("gercek_dil"):

    svm_acc = (
        grup["svm_tahmini"] ==
        grup["gercek_dil"]
    ).mean() * 100

    hibrit_acc = (
        grup["hibrit_tahmini"] ==
        grup["gercek_dil"]
    ).mean() * 100

    belirsiz_orani = (
        grup["hibrit_tahmini"] == "belirsiz"
    ).mean() * 100

    print(f"\nDil: {dil}")
    print("Metin sayısı:", len(grup))
    print(f"SVM Accuracy: %{svm_acc:.2f}")
    print(f"Hibrit Accuracy: %{hibrit_acc:.2f}")
    print(f"Fark: {hibrit_acc - svm_acc:+.2f}")
    print(f"Belirsizlik: %{belirsiz_orani:.2f}")

print("\nHata analizi tamamlandı!")
