import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from nihai_hibrit import normalize

DILLER = ["tr", "az", "en", "de", "es", "pt"]

kisa = pd.read_csv(
    "data/kisa_metinler_temiz.csv",
    keep_default_na=False
)

veriler = {}

for bolum in ["train", "dev", "test"]:

    uzun = pd.read_csv(
        f"data/{bolum}_temiz.csv",
        keep_default_na=False
    )

    uzun["grup"] = "uzun"

    kisa_bolum = kisa[kisa["split"] == bolum].copy()
    kisa_bolum["grup"] = "kisa"

    veri = pd.concat([
        uzun[["sentence", "lang", "grup"]],
        kisa_bolum[["sentence", "lang", "grup"]]
    ], ignore_index=True)

    veri["anahtar"] = veri["sentence"].map(normalize)

    veri = veri[veri["anahtar"] != ""].copy()

    veriler[bolum] = veri

# Veri bolumleri arasindaki ortak metinleri ayir
train = veriler["train"].copy()
dev = veriler["dev"].copy()
test = veriler["test"].copy()

gorulen = set(train["anahtar"]) | set(dev["anahtar"])

test = test[
    ~test["anahtar"].isin(gorulen)
].copy()

train = train[
    ~train["anahtar"].isin(set(dev["anahtar"]))
].copy()

# Ayni metin ve dil tekrarlarini temizle
train = train.drop_duplicates(
    subset=["anahtar", "lang"]
)

test = test.drop_duplicates(
    subset=["anahtar", "lang"]
)

print("Egitim metni:", len(train))
print("Test metni:", len(test))

# Dil ve uzunluk grubu agirliklari
grup_sayilari = train.groupby(
    ["grup", "lang"]
)["lang"].transform("count")

grup_toplamlari = train.groupby(
    "grup"
)["lang"].transform("count")

agirliklar = grup_toplamlari / (6 * grup_sayilari)

ayarlar = [
    ("Karakter", "char", (2, 4)),
    ("Sozcuk", "word", (1, 2))
]

kayitlar = []
dil_kayitlari = []

for ad, analyzer, ngram in ayarlar:

    print(f"\n{ad} modeli egitiliyor...")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram,
            max_features=100000,
            lowercase=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    model.fit(
        train["sentence"],
        train["lang"],
        classifier__sample_weight=agirliklar.to_numpy()
    )

    print("Egitim tamamlandi.")

    sonuc = test.copy()
    sonuc["tahmin"] = model.predict(test["sentence"])

    sonuc["kelime_sayisi"] = sonuc["anahtar"].map(
        lambda x: len(x.split())
    )

    gruplar = [
        ("Genel", sonuc),
        ("Kisa", sonuc[sonuc["grup"] == "kisa"]),
        ("Uzun", sonuc[sonuc["grup"] == "uzun"]),
        ("1 kelime", sonuc[sonuc["kelime_sayisi"] == 1]),
        ("2 kelime", sonuc[sonuc["kelime_sayisi"] == 2])
    ]

    for grup_adi, veri in gruplar:

        acc = accuracy_score(
            veri["lang"], veri["tahmin"]
        ) * 100

        f1 = f1_score(
            veri["lang"],
            veri["tahmin"],
            labels=DILLER,
            average="macro",
            zero_division=0
        ) * 100

        kayitlar.append({
            "model": ad,
            "grup": grup_adi,
            "metin_sayisi": len(veri),
            "accuracy": acc,
            "macro_f1": f1
        })

        dil_f1 = f1_score(
            veri["lang"],
            veri["tahmin"],
            labels=DILLER,
            average=None,
            zero_division=0
        )

        for dil, deger in zip(DILLER, dil_f1):

            dil_kayitlari.append({
                "model": ad,
                "grup": grup_adi,
                "dil": dil,
                "f1": deger * 100
            })

        print(
            f"{grup_adi}: "
            f"Accuracy %{acc:.2f} | "
            f"Macro F1 %{f1:.2f}"
        )

ozet = pd.DataFrame(kayitlar)
dil_ozet = pd.DataFrame(dil_kayitlari)

print("\nNIHAI N-GRAM KARSILASTIRMASI")
print(ozet.round(2).to_string(index=False))

print("\nKISA METINLERDE DIL BAZLI F1")

print(
    dil_ozet[dil_ozet["grup"] == "Kisa"]
    .pivot(index="dil", columns="model", values="f1")
    .round(2)
    .to_string()
)

ozet.to_csv(
    "data/nihai_ngram_karsilastirma.csv",
    index=False,
    encoding="utf-8-sig"
)

dil_ozet.to_csv(
    "data/nihai_ngram_dil_f1.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nKarsilastirma tamamlandi.")
