import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from nihai_hibrit import normalize

DILLER = ["tr", "az", "en", "de", "es", "pt"]

kisa = pd.read_csv(
    "data/kisa_metinler_temiz.csv",
    keep_default_na=False
)

# Egitim ve dogrulama metinleri
gorulen = set()

for bolum in ["train", "dev"]:

    uzun = pd.read_csv(
        f"data/{bolum}_temiz.csv",
        keep_default_na=False
    )

    kisa_bolum = kisa[kisa["split"] == bolum]

    metinler = pd.concat([
        uzun["sentence"],
        kisa_bolum["sentence"]
    ])

    gorulen.update(
        metinler.map(lambda x: normalize(str(x)))
    )

# Mevcut test tahminleri
sonuclar = pd.read_csv(
    "data/nihai_hibrit_test_tahminleri.csv",
    keep_default_na=False
)

sonuclar["normalize"] = sonuclar["metin"].map(
    lambda x: normalize(str(x))
)

temiz = sonuclar[
    ~sonuclar["normalize"].isin(gorulen)
].copy()

ortak = sonuclar[
    sonuclar["normalize"].isin(gorulen)
].copy()

print("Eski test sayisi:", len(sonuclar))
print("Cikarilan ortak satir:", len(ortak))
print("Temiz test sayisi:", len(temiz))

def degerlendir(veri, baslik):

    if veri.empty:
        return

    print("\n" + "=" * 55)
    print(baslik)
    print("=" * 55)

    print("Metin sayisi:", len(veri))

    for yontem in ["svm", "hibrit"]:

        acc = accuracy_score(
            veri["gercek_dil"],
            veri[f"{yontem}_tahmini"]
        )

        f1 = f1_score(
            veri["gercek_dil"],
            veri[f"{yontem}_tahmini"],
            labels=DILLER,
            average="macro",
            zero_division=0
        )

        print(f"{yontem.upper()} Accuracy: %{acc*100:.2f}")
        print(f"{yontem.upper()} Macro F1: %{f1*100:.2f}")

degerlendir(sonuclar, "ESKI TEST")

degerlendir(ortak, "ORTAK METINLER")

degerlendir(temiz, "TEMIZ GENEL TEST")

degerlendir(
    temiz[temiz["veri_grubu"] == "kisa"],
    "TEMIZ KISA METIN TESTI"
)

degerlendir(
    temiz[temiz["veri_grubu"] == "uzun"],
    "TEMIZ UZUN METIN TESTI"
)

for sayi in [1, 2]:

    degerlendir(
        temiz[temiz["kelime_sayisi"] == sayi],
        f"TEMIZ {sayi} KELIMELIK TEST"
    )

temiz.drop(columns=["normalize"]).to_csv(
    "data/sizintisiz_test_tahminleri.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nKontrol tamamlandi.")
