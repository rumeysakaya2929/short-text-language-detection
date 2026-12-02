
import pandas as pd
import unicodedata
import re
import math

from pathlib import Path
from collections import Counter

data_yolu = Path(__file__).parent / "data"

kaynak = data_yolu / "mcv_text_lid.tsv"

sayac = Counter()

metin_sayisi = 0
toplam_kelime = 0


def normalize(metin):

    metin = unicodedata.normalize(
        "NFC", str(metin)
    ).casefold()

    return metin


print("Azerbaycanca eğitim metinleri inceleniyor...")

for parca in pd.read_csv(
    kaynak,
    sep="\t",
    usecols=["sentence", "lang", "split"],
    chunksize=100000
):

    az = parca[
        (parca["lang"] == "az") &
        (parca["split"] == "train")
    ].dropna(subset=["sentence"])

    metin_sayisi += len(az)

    for metin in az["sentence"]:

        temiz = normalize(metin)

        kelimeler = re.findall(
            r"[^\W\d_]+",
            temiz
        )

        for kelime in kelimeler:

            if not kelime.isalpha():
                continue

            if not all(
                "LATIN" in unicodedata.name(harf, "")
                for harf in kelime
            ):
                continue

            sayac[kelime] += 1

            toplam_kelime += 1


print("\nİncelenen metin sayısı:", metin_sayisi)

print("Toplam kelime sayısı:", toplam_kelime)

print("Benzersiz kelime sayısı:", len(sayac))


# En sık kullanılan kelimeleri seç
kayitlar = []

for kelime, adet in sayac.most_common(50000):

    # Yalnızca bir kez geçen kelimeleri ele
    if adet < 2:
        continue

    siklik = math.log10(
        (adet / toplam_kelime) * 1_000_000_000
    )

    kayitlar.append({
        "kelime": kelime,
        "dil": "az",
        "siklik": round(siklik, 2),
        "adet": adet
    })


df = pd.DataFrame(
    kayitlar,
    columns=["kelime", "dil", "siklik", "adet"]
)

dosya = data_yolu / "azerbaycanca_sozluk.csv"

df.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

print("\nAZERBAYCANCA SÖZLÜK ÖZETİ")

print("=" * 45)

print("Temiz kelime sayısı:", len(df))

print("\nEn sık kullanılan 20 kelime:")

print(df.head(20).to_string(index=False))

print("\nDosya kaydedildi:", dosya)

print("\nAzerbaycanca sözlük hazırlama tamamlandı!")
