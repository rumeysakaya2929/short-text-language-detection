import pandas as pd
from nihai_hibrit import normalize

kisa = pd.read_csv("data/kisa_metinler_temiz.csv")

veriler = {}

for bolum in ["train", "dev", "test"]:

    uzun = pd.read_csv(f"data/{bolum}_temiz.csv")

    kisa_bolum = kisa[kisa["split"] == bolum]

    veri = pd.concat(
        [
            uzun[["sentence", "lang"]],
            kisa_bolum[["sentence", "lang"]]
        ],
        ignore_index=True
    )

    veri["normalize"] = veri["sentence"].fillna("").map(
        lambda x: normalize(str(x))
    )

    veriler[bolum] = veri

    print(f"\n{bolum.upper()}")
    print("Toplam metin:", len(veri))
    print("Benzersiz metin:", veri["normalize"].nunique())
    print("Bos metin:", (veri["normalize"] == "").sum())

print("\n" + "=" * 55)
print("VERI SIZINTISI KONTROLU")
print("=" * 55)

for a, b in [
    ("train", "dev"),
    ("train", "test"),
    ("dev", "test")
]:

    ortak = (
        set(veriler[a]["normalize"]) &
        set(veriler[b]["normalize"])
    ) - {""}

    print(f"\n{a.upper()} - {b.upper()}")
    print("Ortak benzersiz metin:", len(ortak))

    etkilenen = veriler[b]["normalize"].isin(ortak)

    print("Etkilenen satir:", etkilenen.sum())

    print(
        f"Etkilenen oran: "
        f"%{etkilenen.mean() * 100:.4f}"
    )

    if ortak:
        print("Ornek ortak metinler:")

        for metin in sorted(ortak)[:10]:
            print(" -", metin)

train_dev = (
    set(veriler["train"]["normalize"]) |
    set(veriler["dev"]["normalize"])
)

test = veriler["test"]

etkilenen = test["normalize"].isin(train_dev)

print("\n" + "=" * 55)
print("GENEL TEST KONTROLU")
print("=" * 55)

print("Toplam test metni:", len(test))
print("Ortak test satiri:", etkilenen.sum())
print("Ortak olmayan test satiri:", (~etkilenen).sum())

print("\nKontrol tamamlandi.")
