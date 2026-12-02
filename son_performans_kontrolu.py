import pandas as pd
from sklearn.metrics import classification_report

df = pd.read_csv(
    "data/sizintisiz_test_tahminleri.csv",
    keep_default_na=False
)

diller = ["tr", "az", "en", "de", "es", "pt"]

kayitlar = []

for grup in ["genel", "kisa", "uzun"]:

    veri = df if grup == "genel" else df[
        df["veri_grubu"] == grup
    ]

    for model in ["svm", "hibrit"]:

        print("\n" + "=" * 55)
        print(grup.upper(), model.upper())
        print("=" * 55)

        rapor = classification_report(
            veri["gercek_dil"],
            veri[f"{model}_tahmini"],
            labels=diller,
            digits=4,
            zero_division=0
        )

        print(rapor)

        sonuc = classification_report(
            veri["gercek_dil"],
            veri[f"{model}_tahmini"],
            labels=diller,
            output_dict=True,
            zero_division=0
        )

        for dil in diller:

            kayitlar.append({
                "grup": grup,
                "model": model,
                "dil": dil,
                "precision": sonuc[dil]["precision"],
                "recall": sonuc[dil]["recall"],
                "f1": sonuc[dil]["f1-score"],
                "support": sonuc[dil]["support"]
            })

pd.DataFrame(kayitlar).to_csv(
    "data/nihai_filtrelenmis_dil_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nKELIME SAYISI KONTROLU")

print(pd.crosstab(
    df["veri_grubu"],
    df["kelime_sayisi"]
).to_string())

uyumsuz = df[
    (
        (df["veri_grubu"] == "kisa") &
        (~df["kelime_sayisi"].between(1, 2))
    ) |
    (
        (df["veri_grubu"] == "uzun") &
        (~df["kelime_sayisi"].between(3, 15))
    )
]

print("\nUyumsuz metin sayisi:", len(uyumsuz))

print(uyumsuz[
    ["metin", "veri_grubu", "kelime_sayisi"]
].to_string(index=False))

print("\nSon performans kontrolu tamamlandi.")
