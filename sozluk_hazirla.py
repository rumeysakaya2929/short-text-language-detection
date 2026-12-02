
import pandas as pd
import unicodedata

from pathlib import Path
from wordfreq import top_n_list, zipf_frequency

diller = ["tr", "en", "de", "es", "pt"]

kayitlar = []

def normalize(kelime):
    return unicodedata.normalize(
        "NFC", kelime
    ).casefold().strip()


for dil in diller:

    print(f"\n{dil.upper()} sözlüğü hazırlanıyor...")

    kelimeler = top_n_list(dil, 50000)

    gorulen = set()

    for kelime in kelimeler:

        temiz = normalize(kelime)

        # Sayıları ve özel karakterleri ele
        if not temiz.isalpha():
            continue

        # Yalnızca Latin alfabesini kabul et
        if not all(
            "LATIN" in unicodedata.name(harf, "")
            for harf in temiz
        ):
            continue

        # Tekrar eden kelimeleri ele
        if temiz in gorulen:
            continue

        gorulen.add(temiz)

        siklik = zipf_frequency(kelime, dil)

        kayitlar.append({
            "kelime": temiz,
            "dil": dil,
            "siklik": siklik
        })

    print("Temiz kelime sayısı:", len(gorulen))


df = pd.DataFrame(kayitlar)

df = df.sort_values(
    ["dil", "siklik"],
    ascending=[True, False]
)

data_yolu = Path(__file__).parent / "data"

data_yolu.mkdir(exist_ok=True)

dosya_yolu = data_yolu / "kelime_sozlukleri.csv"

df.to_csv(
    dosya_yolu,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 45)

print("SÖZLÜK ÖZETİ")

print("=" * 45)

print(df["dil"].value_counts().to_string())

print("\nToplam kayıt:", len(df))

print(
    "Benzersiz kelime sayısı:",
    df["kelime"].nunique()
)

print("\nİlk 10 kayıt:")

print(df.head(10).to_string(index=False))

print("\nDosya kaydedildi:", dosya_yolu)

print("\nSözlük hazırlama tamamlandı!")
