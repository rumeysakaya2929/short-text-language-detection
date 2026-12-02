
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from itertools import product
from sklearn.metrics import accuracy_score, f1_score

from optimize_hibrit import (
    normalize,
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

df["temiz_metin"] = df["sentence"].apply(
    normalize
)

df["kelime_sayisi"] = df["temiz_metin"].apply(
    lambda x: len(x.split())
)

df = df[df["kelime_sayisi"] == 2].copy()

df = df.reset_index(drop=True)

print("İki kelimelik doğrulama metni:", len(df))


def kelime_adaylari(kelime):

    bilgi = SOZLUK.get(kelime)

    if bilgi is None:
        return set()

    adaylar = set(
        bilgi["diller"].split(", ")
    )

    ham = HAM_SOZLUK.get(kelime, {})

    for dil, siklik in ham.items():

        if siklik >= 5.0:
            adaylar.add(dil)

    return adaylar


metinler = df["sentence"].astype(str).tolist()

gercek = df["lang"].to_numpy()

print("\nSVM olasılıkları hesaplanıyor...")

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


# Sözlük bilgilerini bir defa hesapla

hazir_veriler = []

for temiz in df["temiz_metin"]:

    kelime1, kelime2 = temiz.split()

    aday1 = kelime_adaylari(kelime1)
    aday2 = kelime_adaylari(kelime2)

    kesisim = aday1 & aday2

    hazir_veriler.append({
        "aday1": aday1,
        "aday2": aday2,
        "kesisim": kesisim,
        "ortak_ifade": temiz in ORTAK_IFADELER
    })


print("\n" + "=" * 65)
print("SÖZLÜK KAPSAMA ANALİZİ")
print("=" * 65)

eksik = sum(
    not x["aday1"] or not x["aday2"]
    for x in hazir_veriler
)

tek_aday = sum(
    len(x["kesisim"]) == 1
    for x in hazir_veriler
)

cok_aday = sum(
    len(x["kesisim"]) > 1
    for x in hazir_veriler
)

kesisim_yok = sum(
    bool(x["aday1"]) and
    bool(x["aday2"]) and
    not x["kesisim"]
    for x in hazir_veriler
)

print("Eksik sözlük bilgisi:", eksik)
print("Tek dil adayı:", tek_aday)
print("Birden fazla dil adayı:", cok_aday)
print("Kesişim bulunamadı:", kesisim_yok)


# Denenecek karar eşikleri

guven_esikleri = [
    0.50, 0.60, 0.70,
    0.80, 0.85, 0.90,
    0.95, 0.98, 1.00
]

maksimum_aday_sayilari = [
    2, 3, 4, 5, 6
]

kombinasyonlar = list(product(
    guven_esikleri,
    maksimum_aday_sayilari
))

print(
    "\nDenenecek kombinasyon:",
    len(kombinasyonlar)
)

kayitlar = []

for esik, maksimum_aday in kombinasyonlar:

    tahminler = svm_tahmin.copy().astype(object)

    ortak_uyarisi = 0

    for i, bilgi in enumerate(hazir_veriler):

        aday1 = bilgi["aday1"]
        aday2 = bilgi["aday2"]

        kesisim = bilgi["kesisim"]

        # Önceden bilinen ortak ifadeler

        if bilgi["ortak_ifade"]:

            tahminler[i] = "belirsiz"

            continue

        # Eksik sözlük veya kesişim yoksa
        # SVM tahminini koru

        if not aday1 or not aday2 or not kesisim:

            continue

        # Birden fazla ortak dil adayı varsa
        # tahmini koru, uyarı üret

        if len(kesisim) > 1:

            ortak_uyarisi += 1

            continue

        # Çok geniş sözlük adayları bulunan
        # kelimelerde tahmini değiştirme

        if (
            len(aday1) > maksimum_aday
            or len(aday2) > maksimum_aday
        ):

            continue

        # Tek ortak dil adayı

        sozluk_dili = next(iter(kesisim))

        if (
            sozluk_dili != svm_tahmin[i]
            and svm_guven[i] < esik
        ):

            tahminler[i] = sozluk_dili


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
        "guven_esigi": esik,
        "maksimum_aday": maksimum_aday,
        "accuracy": acc * 100,
        "macro_f1": macro_f1 * 100,
        "kapsama": (~belirsiz).mean() * 100,
        "duzeltilen_hata": duzeltilen,
        "yeni_hata": yeni_hata,
        "ortak_uyarisi": ortak_uyarisi,
        "belirsiz_sayisi": belirsiz.sum()
    })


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
    (sonuc["accuracy"] > svm_acc * 100) &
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


# En iyi kombinasyondaki değişiklikleri incele

en_iyi = sonuc.iloc[0]

esik = en_iyi["guven_esigi"]

maksimum_aday = en_iyi["maksimum_aday"]

degisiklikler = []

for i, bilgi in enumerate(hazir_veriler):

    if bilgi["ortak_ifade"]:
        continue

    kesisim = bilgi["kesisim"]

    if len(kesisim) != 1:
        continue

    if (
        len(bilgi["aday1"]) > maksimum_aday
        or len(bilgi["aday2"]) > maksimum_aday
    ):

        continue

    sozluk_dili = next(iter(kesisim))

    if (
        sozluk_dili != svm_tahmin[i]
        and svm_guven[i] < esik
    ):

        degisiklikler.append({
            "metin": metinler[i],
            "gercek_dil": gercek[i],
            "svm": svm_tahmin[i],
            "hibrit": sozluk_dili,
            "svm_guveni": round(
                svm_guven[i] * 100, 2
            ),
            "durum": (
                "Düzeltildi"
                if sozluk_dili == gercek[i]
                else "Yeni hata"
                if svm_tahmin[i] == gercek[i]
                else "Yanlış tahmin değişti"
            )
        })

print("\n" + "=" * 65)
print("EN İYİ KOMBİNASYONDAKİ DEĞİŞİKLİKLER")
print("=" * 65)

degisiklik_df = pd.DataFrame(degisiklikler)

if not degisiklik_df.empty:

    print(
        degisiklik_df.head(80)
        .to_string(index=False)
    )

else:

    print("Değiştirilen tahmin yok.")

dosya = (
    ANA_KLASOR / "data" /
    "iki_kelime_optimizasyon_sonuclari.csv"
)

sonuc.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

degisiklik_df.to_csv(
    ANA_KLASOR / "data" /
    "iki_kelime_degisiklikleri.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSonuçlar kaydedildi:", dosya)

print("\nİki kelime optimizasyonu tamamlandı!")
