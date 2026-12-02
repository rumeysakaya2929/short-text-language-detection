import pandas as pd

# Kullanacağımız 6 dil
diller = ["tr", "az", "en", "de", "es", "pt"]

# Her dil için sayaç
sayac = {
    dil: {1: 0, 2: 0}
    for dil in diller
}

# Büyük veri setini parça parça oku
for parca in pd.read_csv(
    "data/mcv_text_lid.tsv",
    sep="\t",
    usecols=["sentence", "lang"],
    chunksize=100000
):

    # Yalnızca seçtiğimiz diller
    parca = parca[parca["lang"].isin(diller)].copy()

    # Boş metinleri çıkar
    parca = parca.dropna(subset=["sentence"])

    # Kelime sayılarını hesapla
    parca["kelime_sayisi"] = (
        parca["sentence"].astype(str).str.split().str.len()
    )

    # 1 ve 2 kelimelik metinleri say
    for dil in diller:
        dil_verisi = parca[parca["lang"] == dil]

        sayac[dil][1] += (
            dil_verisi["kelime_sayisi"] == 1
        ).sum()

        sayac[dil][2] += (
            dil_verisi["kelime_sayisi"] == 2
        ).sum()

# Sonuçları göster
print("\n1-2 KELİMELİK METİN DAĞILIMI\n")

toplam = 0

for dil in diller:
    bir = sayac[dil][1]
    iki = sayac[dil][2]

    toplam += bir + iki

    print(
        f"{dil}: "
        f"1 kelime = {bir}, "
        f"2 kelime = {iki}, "
        f"Toplam = {bir + iki}"
    )

print("\nGENEL TOPLAM:", toplam)