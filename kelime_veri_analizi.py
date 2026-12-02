
import pandas as pd
import unicodedata

# İncelenecek ifadeler
ifadeler = [
    "despacito",
    "gracias",
    "qué tal",
    "por favor",
    "sorry",
    "awesome",
    "tchau",
    "naber"
]

def normalize(metin):
    return " ".join(
        unicodedata.normalize(
            "NFC", str(metin)
        ).casefold().split()
    )

# Eğitim verilerini yükle
uzun = pd.read_csv("data/train_temiz.csv")
kisa = pd.read_csv("data/kisa_metinler_temiz.csv")

kisa = kisa[kisa["split"] == "train"]

train = pd.concat(
    [
        uzun[["sentence", "lang"]],
        kisa[["sentence", "lang"]]
    ],
    ignore_index=True
)

train["normal"] = train["sentence"].apply(normalize)

print("Toplam eğitim metni:", len(train))

for ifade in ifadeler:

    aranan = normalize(ifade)

    # Tam eşleşme
    tam = train[
        train["normal"] == aranan
    ]

    # Daha uzun metinlerde geçme durumu
    iceren = train[
        train["normal"].str.contains(
            aranan,
            regex=False,
            na=False
        )
    ]

    print("\n" + "=" * 45)
    print("İFADE:", ifade)
    print("=" * 45)

    print("Tam eşleşme sayısı:", len(tam))

    if len(tam) > 0:
        print("Tam eşleşme dilleri:")
        print(tam["lang"].value_counts().to_string())

    print("İçeren metin sayısı:", len(iceren))

    if len(iceren) > 0:

        print("\nİçeren metinlerin dil dağılımı:")
        print(iceren["lang"].value_counts().to_string())

        print("\nÖrnek metinler:")

        print(
            iceren[["sentence", "lang"]]
            .head(10)
            .to_string(index=False)
        )

print("\nKelime veri analizi tamamlandı!")
