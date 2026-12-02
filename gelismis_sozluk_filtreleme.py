
import pandas as pd
import json

from pathlib import Path

data_yolu = Path(__file__).parent / "data"

df = pd.read_csv(
    data_yolu / "alti_dil_sozlugu.csv",
    keep_default_na=False
)

# Deneysel filtreleme eşikleri
MIN_TEK_DIL = 3.0
MIN_ORTAK = 4.0
MAX_FARK = 1.5

# Her kelimenin en yüksek sıklığı
df["maksimum"] = df.groupby(
    "kelime"
)["siklik"].transform("max")

# Kelimenin bulunduğu dil sayısı
df["kaynak_dil_sayisi"] = df.groupby(
    "kelime"
)["dil"].transform("nunique")

# En yüksek sıklıkla arasındaki fark
df["fark"] = (
    df["maksimum"] - df["siklik"]
)

# Tek dilde bulunan kelimeler
tek_kosul = (
    (df["kaynak_dil_sayisi"] == 1) &
    (df["siklik"] >= MIN_TEK_DIL)
)

# Birden fazla dilde bulunan kelimeler
coklu_kosul = (
    (df["kaynak_dil_sayisi"] >= 2) &
    (df["siklik"] >= MIN_ORTAK) &
    (df["fark"] <= MAX_FARK)
)

filtreli = df[
    tek_kosul | coklu_kosul
].copy()

filtreli = filtreli.sort_values(
    ["kelime", "siklik"],
    ascending=[True, False]
)

kayitlar = []

for kelime, grup in filtreli.groupby(
    "kelime", sort=False
):

    diller = grup["dil"].tolist()

    sikliklar = dict(
        zip(
            grup["dil"],
            grup["siklik"]
        )
    )

    durum = (
        "ortak_aday"
        if len(diller) >= 2
        else "baskin_aday"
    )

    kayitlar.append({
        "kelime": kelime,
        "durum": durum,
        "diller": ", ".join(diller),
        "dil_sayisi": len(diller),
        "sikliklar": json.dumps(
            sikliklar,
            ensure_ascii=False
        ),
        "az_kaynak_farkli": "az" in diller
    })

sonuc = pd.DataFrame(kayitlar)

ortak = sonuc[
    sonuc["durum"] == "ortak_aday"
]

baskin = sonuc[
    sonuc["durum"] == "baskin_aday"
]

print("GELİŞMİŞ FİLTRELEME SONUÇLARI")
print("=" * 50)

print("Toplam kelime:", len(sonuc))

print("Ortak kelime adayı:", len(ortak))

print("Baskın dil adayı:", len(baskin))

print("\nOrtak kelime dağılımı:")

print(
    ortak["dil_sayisi"]
    .value_counts()
    .sort_index()
    .to_string()
)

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
    "naber",
    "adidas",
    "abdullah",
    "albert",
    "hello",
    "merhaba",
    "hola",
    "olá",
    "salam",
    "hallo"
]

print("\nÖRNEK KELİME KONTROLLERİ")
print("=" * 50)

for kelime in ornekler:

    bulunan = sonuc[
        sonuc["kelime"] == kelime
    ]

    if bulunan.empty:

        print(
            f"{kelime}: Filtreyi geçemedi"
        )

    else:

        satir = bulunan.iloc[0]

        print(
            f"{kelime}: "
            f"{satir['durum'].upper()} -> "
            f"{satir['diller']}"
        )

dosya = data_yolu / "gelismis_kelime_sozlugu.csv"

sonuc.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

print("\nDosya kaydedildi:", dosya)

print("\nGelişmiş filtreleme tamamlandı!")
