
import pandas as pd
import unicodedata
import json

from pathlib import Path

data_yolu = Path(__file__).parent / "data"

# İki sözlük dosyasını yükle
sozluk = pd.read_csv(
    data_yolu / "kelime_sozlukleri.csv",
    keep_default_na=False
)

az_sozluk = pd.read_csv(
    data_yolu / "azerbaycanca_sozluk.csv",
    keep_default_na=False
)

# Altı dili birleştir
df = pd.concat(
    [
        sozluk[["kelime", "dil", "siklik"]],
        az_sozluk[["kelime", "dil", "siklik"]]
    ],
    ignore_index=True
)


def normalize(kelime):
    return unicodedata.normalize(
        "NFC", str(kelime)
    ).casefold().strip()


df["kelime"] = df["kelime"].apply(normalize)

df = df[df["kelime"].str.isalpha()]

df = df.drop_duplicates(
    subset=["kelime", "dil"]
)

print("Toplam sözlük kaydı:", len(df))

print(
    "Benzersiz kelime sayısı:",
    df["kelime"].nunique()
)

# Birden fazla dilde bulunan kelimeleri belirle
dil_sayilari = df.groupby(
    "kelime"
)["dil"].nunique()

ortak_kelimeler = dil_sayilari[
    dil_sayilari >= 2
].index

ortak_df = df[
    df["kelime"].isin(ortak_kelimeler)
]

kayitlar = []

for kelime, grup in ortak_df.groupby("kelime"):

    diller = sorted(grup["dil"].tolist())

    sikliklar = {
        satir["dil"]: float(satir["siklik"])
        for _, satir in grup.iterrows()
    }

    kayitlar.append({
        "kelime": kelime,
        "diller": ", ".join(diller),
        "dil_sayisi": len(diller),
        "sikliklar": json.dumps(
            sikliklar,
            ensure_ascii=False
        )
    })


sonuc = pd.DataFrame(kayitlar)

sonuc = sonuc.sort_values(
    ["dil_sayisi", "kelime"],
    ascending=[False, True]
)

print("\nORTAK KELİME ADAYLARI")

print("=" * 50)

print(
    "Toplam ortak kelime adayı:",
    len(sonuc)
)

print("\nDil sayısına göre dağılım:")

print(
    sonuc["dil_sayisi"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nİlk 30 ortak kelime adayı:")

print(
    sonuc.head(30).to_string(index=False)
)

# Örnek kelimeleri kontrol et
ornekler = [
    "casa",
    "amor",
    "amigo",
    "no",
    "die",
    "yer",
    "yaz",
    "bir",
    "su",
    "ana",
    "despacito",
    "gracias",
    "awesome",
    "sorry",
    "tchau",
    "naber"
]

print("\nÖRNEK KELİMELERİN DİL DAĞILIMI")

print("=" * 50)

for kelime in ornekler:

    bulunan = df[
        df["kelime"] == normalize(kelime)
    ]

    if bulunan.empty:

        print(f"\n{kelime}: Bulunamadı")

    else:

        print(f"\n{kelime}:")

        print(
            bulunan[["dil", "siklik"]]
            .to_string(index=False)
        )


# Sonuçları kaydet
dosya = data_yolu / "ortak_kelime_adaylari.csv"

sonuc.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

# Birleştirilmiş sözlüğü de kaydet
df.to_csv(
    data_yolu / "alti_dil_sozlugu.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDosya kaydedildi:", dosya)

print("\nOrtak kelime çıkarma tamamlandı!")
