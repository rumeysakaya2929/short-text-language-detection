
import pandas as pd
import numpy as np
import joblib
import unicodedata
import re

from pathlib import Path
from itertools import product
from sklearn.metrics import accuracy_score, f1_score

from hibrit_dil_tespiti import (
    SOZLUK,
    HAM_SOZLUK,
    ORTAK_IFADELER
)

ANA_KLASOR = Path(__file__).parent

DILLER = ["tr", "az", "en", "de", "es", "pt"]

model = joblib.load(
    ANA_KLASOR / "models" /
    "kalibre_svm_modeli.pkl"
)

df = pd.read_csv(
    ANA_KLASOR / "data" /
    "kisa_metinler_temiz.csv",
    keep_default_na=False
)

df = df[df["split"] == "dev"].copy()
df = df.reset_index(drop=True)


def normalize(metin):

    metin = unicodedata.normalize(
        "NFC", str(metin)
    )

    # Türkçe büyük İ karakterini koru
    metin = metin.replace("İ", "i")

    metin = metin.casefold()

    metin = unicodedata.normalize(
        "NFC", metin
    )

    # Kelime içindeki kesme ve tireleri koru
    metin = re.sub(
        r"[^\w\s'’\-]",
        " ",
        metin
    )

    return " ".join(metin.split())


metinler = df["sentence"].astype(str).tolist()

gercek = df["lang"].to_numpy()

print("Doğrulama metni:", len(df))

print("SVM olasılıkları hesaplanıyor...")

olasiliklar = model.predict_proba(metinler)

siniflar = np.array(model.classes_)

svm_tahmin = siniflar[
    np.argmax(olasiliklar, axis=1)
]

svm_guven = np.max(
    olasiliklar, axis=1
)

svm_acc = accuracy_score(
    gercek, svm_tahmin
)

svm_f1 = f1_score(
    gercek,
    svm_tahmin,
    labels=DILLER,
    average="macro",
    zero_division=0
)

print(f"SVM Accuracy: %{svm_acc * 100:.2f}")

print(f"SVM Macro F1: %{svm_f1 * 100:.2f}")

print("\nSözlük adayları hazırlanıyor...")

hazir_veriler = []

for i, metin in enumerate(metinler):

    temiz = normalize(metin)

    adaylar = []

    ortak_ifade = False

    if temiz in ORTAK_IFADELER:

        adaylar = ORTAK_IFADELER[temiz]

        ortak_ifade = True

    elif len(temiz.split()) == 1:

        bilgi = SOZLUK.get(temiz)

        if bilgi is not None:

            adaylar = bilgi["diller"].split(", ")

            ham = HAM_SOZLUK.get(temiz, {})

            ek_adaylar = [
                dil
                for dil, siklik in ham.items()
                if siklik >= 5.0
            ]

            adaylar = list(
                dict.fromkeys(
                    adaylar + ek_adaylar
                )
            )

    hazir_veriler.append({
        "adaylar": adaylar,
        "ortak_ifade": ortak_ifade
    })


# Denenecek eşikler

degistirme_esikleri = [
    0.50, 0.60, 0.70,
    0.80, 0.85, 0.90,
    0.95, 0.98
]

belirsizlik_esikleri = [
    0.50, 0.60, 0.70,
    0.80, 0.90, 0.95
]

fark_esikleri = [
    0.10, 0.20, 0.30,
    0.40, 0.50
]

kombinasyonlar = list(product(
    degistirme_esikleri,
    belirsizlik_esikleri,
    fark_esikleri
))

print(
    "\nDenenecek kombinasyon:",
    len(kombinasyonlar)
)

kayitlar = []

for sira, (
    degistirme,
    belirsizlik,
    fark
) in enumerate(kombinasyonlar):

    tahminler = svm_tahmin.copy().astype(object)

    for i, bilgi in enumerate(hazir_veriler):

        adaylar = bilgi["adaylar"]

        if not adaylar:
            continue

        svm_dil = svm_tahmin[i]

        guven = svm_guven[i]

        if bilgi["ortak_ifade"]:

            tahminler[i] = "belirsiz"

            continue

        # Tek sözlük adayı
        if len(adaylar) == 1:

            sozluk_dili = adaylar[0]

            if sozluk_dili != svm_dil:

                if guven < degistirme:

                    tahminler[i] = sozluk_dili

                else:

                    tahminler[i] = "belirsiz"

        # Birden fazla sözlük adayı
        else:

            aday_olasiliklari = sorted(
                [
                    (
                        dil,
                        olasiliklar[
                            i,
                            np.where(
                                siniflar == dil
                            )[0][0]
                        ]
                    )
                    for dil in adaylar
                ],
                key=lambda x: x[1],
                reverse=True
            )

            birinci = aday_olasiliklari[0]

            ikinci = aday_olasiliklari[1]

            olasilik_farki = (
                birinci[1] - ikinci[1]
            )

            if (
                svm_dil in adaylar
                and guven >= belirsizlik
                and olasilik_farki >= fark
            ):

                tahminler[i] = svm_dil

            else:

                tahminler[i] = "belirsiz"

    acc = accuracy_score(
        gercek, tahminler
    )

    macro_f1 = f1_score(
        gercek,
        tahminler,
        labels=DILLER,
        average="macro",
        zero_division=0
    )

    belirsiz = tahminler == "belirsiz"

    kapsama = (~belirsiz).mean()

    duzeltilen = (
        (svm_tahmin != gercek) &
        (tahminler == gercek)
    ).sum()

    yeni_hata = (
        (svm_tahmin == gercek) &
        (tahminler != gercek) &
        (~belirsiz)
    ).sum()

    kayitlar.append({
        "degistirme_esigi": degistirme,
        "belirsizlik_esigi": belirsizlik,
        "fark_esigi": fark,
        "accuracy": acc * 100,
        "macro_f1": macro_f1 * 100,
        "kapsama": kapsama * 100,
        "belirsiz_sayisi": belirsiz.sum(),
        "duzeltilen_hata": duzeltilen,
        "yeni_hata": yeni_hata
    })

    if (sira + 1) % 30 == 0:

        print(
            f"İlerleme: "
            f"{sira + 1}/{len(kombinasyonlar)}"
        )


sonuc = pd.DataFrame(kayitlar)

sonuc = sonuc.sort_values(
    ["accuracy", "macro_f1"],
    ascending=False
)

print("\n" + "=" * 65)
print("ACCURACY DEĞERİNE GÖRE EN İYİ 10 SONUÇ")
print("=" * 65)

print(
    sonuc.head(10)
    .round(2)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("MACRO F1 DEĞERİNE GÖRE EN İYİ 10 SONUÇ")
print("=" * 65)

print(
    sonuc.sort_values(
        "macro_f1",
        ascending=False
    )
    .head(10)
    .round(2)
    .to_string(index=False)
)

print("\n" + "=" * 65)
print("HEM ACCURACY HEM F1 DEĞERİNİ ARTIRANLAR")
print("=" * 65)

iyilesen = sonuc[
    (sonuc["accuracy"] >= svm_acc * 100) &
    (sonuc["macro_f1"] > svm_f1 * 100)
]

print("Kombinasyon sayısı:", len(iyilesen))

if not iyilesen.empty:

    print(
        iyilesen.head(10)
        .round(2)
        .to_string(index=False)
    )

else:

    print("İki ölçümü birlikte artıran sonuç yok.")

dosya = (
    ANA_KLASOR / "data" /
    "hibrit_optimizasyon_sonuclari.csv"
)

sonuc.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

print("\nSonuçlar kaydedildi:", dosya)

print("\nHibrit optimizasyon tamamlandı!")
