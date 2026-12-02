import pandas as pd

diller = ["tr", "az", "en", "de", "es", "pt"]

sonuclar = []

for parca in pd.read_csv(
    "data/mcv_text_lid.tsv",
    sep="\t",
    usecols=["sentence", "lang", "split"],
    chunksize=100000
):

    parca = parca[
        parca["lang"].isin(diller)
    ].copy()

    parca = parca.dropna(
        subset=["sentence", "split"]
    )

    parca["kelime_sayisi"] = (
        parca["sentence"]
        .astype(str)
        .str.split()
        .str.len()
    )

    # Yalnızca 1-2 kelimelik metinler
    parca = parca[
        parca["kelime_sayisi"].isin([1, 2])
    ]

    sayilar = (
        parca.groupby(
            ["lang", "split", "kelime_sayisi"]
        )
        .size()
        .reset_index(name="adet")
    )

    sonuclar.append(sayilar)

# Parçalardan gelen sonuçları birleştir
sonuc = pd.concat(sonuclar)

sonuc = (
    sonuc.groupby(
        ["lang", "split", "kelime_sayisi"]
    )["adet"]
    .sum()
    .unstack(fill_value=0)
)

print("\nKISA METİNLERİN VERİ DAĞILIMI\n")
print(sonuc.to_string())

print("\nTOPLAM:")
print(sonuc.sum().sum())