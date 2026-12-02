
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

from hibrit_dil_tespiti import dil_analizi, normalize

ANA_KLASOR = Path(__file__).parent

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

print("Doğrulama metni sayısı:", len(df))

kayitlar = []

for i, satir in df.iterrows():

    metin = str(satir["sentence"])
    gercek = satir["lang"]

    sonuc = dil_analizi(metin, model)

    if sonuc["durum"] == "hata":
        continue

    belirsiz = sonuc["durum"] == "belirsiz"

    adaylar = sonuc.get("olasi_diller", [])

    hibrit = (
        "belirsiz"
        if belirsiz
        else sonuc["dil"]
    )

    kayitlar.append({
        "metin": metin,
        "gercek_dil": gercek,
        "kelime_sayisi": len(
            normalize(metin).split()
        ),
        "svm_tahmini": sonuc["model_tahmini"],
        "hibrit_tahmini": hibrit,
        "belirsiz": belirsiz,
        "adaylar": ", ".join(adaylar),
        "gercek_dil_adaylarda": gercek in adaylar,
        "yontem": sonuc["yontem"]
    })

    if (i + 1) % 500 == 0:

        print(
            f"İlerleme: {i + 1}/{len(df)}"
        )


sonuclar = pd.DataFrame(kayitlar)

DILLER = ["tr", "az", "en", "de", "es", "pt"]


def degerlendir(veri, baslik):

    print("\n" + "=" * 55)

    print(baslik)

    print("=" * 55)

    if veri.empty:
        print("Veri bulunamadı.")
        return

    gercek = veri["gercek_dil"]

    svm = veri["svm_tahmini"]

    hibrit = veri["hibrit_tahmini"]

    svm_acc = accuracy_score(gercek, svm)

    svm_f1 = f1_score(
        gercek,
        svm,
        labels=DILLER,
        average="macro",
        zero_division=0
    )

    hibrit_acc = accuracy_score(
        gercek, hibrit
    )

    hibrit_f1 = f1_score(
        gercek,
        hibrit,
        labels=DILLER,
        average="macro",
        zero_division=0
    )

    print("Metin sayısı:", len(veri))

    print(f"SVM Accuracy: %{svm_acc * 100:.2f}")

    print(f"SVM Macro F1: %{svm_f1 * 100:.2f}")

    print(
        f"Hibrit Accuracy: %{hibrit_acc * 100:.2f}"
    )

    print(
        f"Hibrit Macro F1: %{hibrit_f1 * 100:.2f}"
    )

    kesin = veri[~veri["belirsiz"]]

    belirsiz = veri[veri["belirsiz"]]

    print("\nBelirsiz sonuç:", len(belirsiz))

    print(
        f"Belirsizlik oranı: "
        f"%{len(belirsiz) / len(veri) * 100:.2f}"
    )

    print(
        f"Tahmin kapsama oranı: "
        f"%{len(kesin) / len(veri) * 100:.2f}"
    )

    if not kesin.empty:

        kesin_acc = accuracy_score(
            kesin["gercek_dil"],
            kesin["hibrit_tahmini"]
        )

        print(
            f"Belirsizler hariç hibrit Accuracy: "
            f"%{kesin_acc * 100:.2f}"
        )

    if not belirsiz.empty:

        aday_basari = belirsiz[
            "gercek_dil_adaylarda"
        ].mean()

        print(
            f"Gerçek dilin adaylarda bulunma oranı: "
            f"%{aday_basari * 100:.2f}"
        )

    duzeltilen = veri[
        (veri["svm_tahmini"] != gercek) &
        (veri["hibrit_tahmini"] == gercek)
    ]

    yeni_hata = veri[
        (veri["svm_tahmini"] == gercek) &
        (veri["hibrit_tahmini"] != gercek) &
        (~veri["belirsiz"])
    ]

    dogrudan_belirsiz = veri[
        (veri["svm_tahmini"] == gercek) &
        (veri["belirsiz"])
    ]

    print(
        "\nDüzeltilen SVM hatası:",
        len(duzeltilen)
    )

    print(
        "Oluşturulan yeni yanlış tahmin:",
        len(yeni_hata)
    )

    print(
        "Doğru SVM tahmininden belirsizliğe:",
        len(dogrudan_belirsiz)
    )


degerlendir(
    sonuclar,
    "GENEL KISA METİN SONUÇLARI"
)

degerlendir(
    sonuclar[sonuclar["kelime_sayisi"] == 1],
    "TEK KELİMELİK METİNLER"
)

degerlendir(
    sonuclar[sonuclar["kelime_sayisi"] == 2],
    "İKİ KELİMELİK METİNLER"
)

dosya = (
    ANA_KLASOR / "data" /
    "hibrit_dev_sonuclari.csv"
)

sonuclar.to_csv(
    dosya,
    index=False,
    encoding="utf-8-sig"
)

print("\nSonuçlar kaydedildi:", dosya)

print("\nHibrit değerlendirme tamamlandı!")
