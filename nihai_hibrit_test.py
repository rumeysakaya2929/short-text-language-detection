
import pandas as pd
import numpy as np
import joblib
import time

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from nihai_hibrit import (
    dil_analizi,
    normalize,
    DILLER
)

ANA_KLASOR = Path(__file__).parent

DIL_KODLARI = [
    "tr", "az", "en", "de", "es", "pt"
]

baslangic = time.time()


# ==========================================
# MODELİ YÜKLE
# ==========================================

print("Model yükleniyor...")

model = joblib.load(
    ANA_KLASOR / "models" /
    "kalibre_svm_modeli.pkl"
)


# ==========================================
# TEST VERİLERİNİ YÜKLE
# ==========================================

kisa = pd.read_csv(
    ANA_KLASOR / "data" /
    "kisa_metinler_temiz.csv",
    keep_default_na=False
)

kisa = kisa[
    kisa["split"] == "test"
].copy()

kisa["veri_grubu"] = "kisa"

uzun = pd.read_csv(
    ANA_KLASOR / "data" /
    "test_temiz.csv",
    keep_default_na=False
)

uzun["veri_grubu"] = "uzun"

df = pd.concat(
    [kisa, uzun],
    ignore_index=True
)

print("\nKısa test metni:", len(kisa))
print("Uzun test metni:", len(uzun))
print("Toplam test metni:", len(df))


# ==========================================
# HİBRİT TAHMİNLERİ OLUŞTUR
# ==========================================

kayitlar = []

print("\nHibrit test başlatılıyor...")

for i, satir in enumerate(
    df.itertuples(index=False)
):

    metin = str(satir.sentence)

    gercek_dil = satir.lang

    kelime_sayisi = len(
        normalize(metin).split()
    )

    sonuc = dil_analizi(
        metin, model
    )

    if sonuc["durum"] == "hata":

        # Geçersiz girdileri testten çıkarmıyoruz.
        # SVM tahminini ayrıca hesaplıyoruz.

        olasilik = model.predict_proba(
            [metin]
        )[0]

        indeks = np.argmax(olasilik)

        svm_dil = model.classes_[indeks]

        kayitlar.append({
            "metin": metin,
            "gercek_dil": gercek_dil,
            "veri_grubu": satir.veri_grubu,
            "kelime_sayisi": kelime_sayisi,
            "svm_tahmini": svm_dil,
            "svm_guveni": float(
                olasilik[indeks] * 100
            ),
            "hibrit_tahmini": "hata",
            "hibrit_guveni": None,
            "belirsiz": False,
            "gecersiz": True,
            "ortak_uyarisi": False,
            "adaylar": "",
            "aday_isabeti": False,
            "yontem": "Girdi kontrolü",
            "uyari": sonuc.get("mesaj", "")
        })

    else:

        belirsiz = (
            sonuc["durum"] == "belirsiz"
        )

        hibrit_dil = (
            "belirsiz"
            if belirsiz
            else sonuc["dil"]
        )

        adaylar = set(
            sonuc.get("olasi_diller", [])
        )

        if not belirsiz:
            adaylar.add(hibrit_dil)

        kayitlar.append({

            "metin": metin,

            "gercek_dil": gercek_dil,

            "veri_grubu": satir.veri_grubu,

            "kelime_sayisi": kelime_sayisi,

            "svm_tahmini": sonuc[
                "model_tahmini"
            ],

            "svm_guveni": sonuc[
                "model_guveni"
            ],

            "hibrit_tahmini": hibrit_dil,

            "hibrit_guveni": sonuc.get(
                "guven"
            ),

            "belirsiz": belirsiz,

            "gecersiz": False,

            "ortak_uyarisi": sonuc.get(
                "ortak_kelime", False
            ),

            "adaylar": ", ".join(
                sorted(adaylar)
            ),

            "aday_isabeti": (
                gercek_dil in adaylar
            ),

            "yontem": sonuc["yontem"],

            "uyari": sonuc.get("uyari")
        })

    if (
        (i + 1) % 1000 == 0
        or i + 1 == len(df)
    ):

        print(
            f"İlerleme: {i + 1}/{len(df)}"
        )


sonuclar = pd.DataFrame(kayitlar)

sonuclar["svm_dogru"] = (
    sonuclar["gercek_dil"] ==
    sonuclar["svm_tahmini"]
)

sonuclar["hibrit_dogru"] = (
    sonuclar["gercek_dil"] ==
    sonuclar["hibrit_tahmini"]
)

ozet_kayitlari = []


# ==========================================
# PERFORMANS DEĞERLENDİRME FONKSİYONU
# ==========================================

def degerlendir(veri, baslik):

    if veri.empty:
        return

    gercek = veri["gercek_dil"]

    svm = veri["svm_tahmini"]

    hibrit = veri["hibrit_tahmini"]

    svm_acc = accuracy_score(
        gercek, svm
    )

    hibrit_acc = accuracy_score(
        gercek, hibrit
    )

    svm_f1 = f1_score(
        gercek,
        svm,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    hibrit_f1 = f1_score(
        gercek,
        hibrit,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    svm_precision = precision_score(
        gercek,
        svm,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    hibrit_precision = precision_score(
        gercek,
        hibrit,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    svm_recall = recall_score(
        gercek,
        svm,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    hibrit_recall = recall_score(
        gercek,
        hibrit,
        labels=DIL_KODLARI,
        average="macro",
        zero_division=0
    )

    duzeltilen = (
        (~veri["svm_dogru"]) &
        veri["hibrit_dogru"]
    ).sum()

    yeni_hata = (
        veri["svm_dogru"] &
        (~veri["hibrit_dogru"]) &
        (~veri["belirsiz"]) &
        (~veri["gecersiz"])
    ).sum()

    dogrudan_belirsiz = (
        veri["svm_dogru"] &
        veri["belirsiz"]
    ).sum()

    dogrudan_gecersiz = (
        veri["svm_dogru"] &
        veri["gecersiz"]
    ).sum()

    kesin = veri[
        (~veri["belirsiz"]) &
        (~veri["gecersiz"])
    ]

    kapsama = len(kesin) / len(veri)

    print("\n" + "=" * 65)
    print(baslik)
    print("=" * 65)

    print("Metin sayısı:", len(veri))

    print(f"SVM Accuracy: %{svm_acc*100:.2f}")

    print(
        f"Hibrit Accuracy: %{hibrit_acc*100:.2f}"
    )

    print(f"SVM Macro F1: %{svm_f1*100:.2f}")

    print(
        f"Hibrit Macro F1: %{hibrit_f1*100:.2f}"
    )

    print(
        f"SVM Macro Precision: "
        f"%{svm_precision*100:.2f}"
    )

    print(
        f"Hibrit Macro Precision: "
        f"%{hibrit_precision*100:.2f}"
    )

    print(
        f"SVM Macro Recall: "
        f"%{svm_recall*100:.2f}"
    )

    print(
        f"Hibrit Macro Recall: "
        f"%{hibrit_recall*100:.2f}"
    )

    print(
        "Düzeltilen SVM hatası:",
        duzeltilen
    )

    print(
        "Oluşturulan yeni hata:",
        yeni_hata
    )

    print(
        "Doğru SVM'den belirsizliğe:",
        dogrudan_belirsiz
    )

    print(
        "Doğru SVM'den geçersiz girdiye:",
        dogrudan_gecersiz
    )

    print(
        "Belirsiz sonuç:",
        veri["belirsiz"].sum()
    )

    print(
        "Geçersiz girdi:",
        veri["gecersiz"].sum()
    )

    print(
        "Ortak dil uyarısı:",
        veri["ortak_uyarisi"].sum()
    )

    print(
        f"Tahmin kapsama oranı: "
        f"%{kapsama*100:.2f}"
    )

    print(
        "En az bir doğru dil gösterme:",
        f"%{veri['aday_isabeti'].mean()*100:.2f}"
    )

    secici_acc = np.nan

    if not kesin.empty:

        secici_acc = (
            kesin["hibrit_dogru"].mean()
        )

        print(
            "Belirsiz ve geçersizler hariç "
            "hibrit Accuracy:",
            f"%{secici_acc*100:.2f}"
        )

        print(
            "Aynı metinlerde SVM Accuracy:",
            f"%{kesin['svm_dogru'].mean()*100:.2f}"
        )

    ozet_kayitlari.append({

        "grup": baslik,

        "metin_sayisi": len(veri),

        "svm_accuracy": svm_acc * 100,

        "hibrit_accuracy": hibrit_acc * 100,

        "svm_macro_f1": svm_f1 * 100,

        "hibrit_macro_f1": hibrit_f1 * 100,

        "svm_precision": svm_precision * 100,

        "hibrit_precision": (
            hibrit_precision * 100
        ),

        "svm_recall": svm_recall * 100,

        "hibrit_recall": hibrit_recall * 100,

        "kapsama": kapsama * 100,

        "secici_accuracy": secici_acc * 100,

        "duzeltilen_hata": duzeltilen,

        "yeni_hata": yeni_hata,

        "dogrudan_belirsiz": dogrudan_belirsiz,

        "dogrudan_gecersiz": dogrudan_gecersiz,

        "belirsiz_sayisi": (
            veri["belirsiz"].sum()
        ),

        "gecersiz_sayisi": (
            veri["gecersiz"].sum()
        ),

        "ortak_uyarisi": (
            veri["ortak_uyarisi"].sum()
        )

    })


# ==========================================
# GENEL VE VERİ GRUBU SONUÇLARI
# ==========================================

degerlendir(
    sonuclar,
    "GENEL NİHAİ TEST SONUÇLARI"
)

degerlendir(
    sonuclar[
        sonuclar["veri_grubu"] == "kisa"
    ],
    "KISA METİN TEST SONUÇLARI"
)

degerlendir(
    sonuclar[
        sonuclar["veri_grubu"] == "uzun"
    ],
    "UZUN METİN TEST SONUÇLARI"
)


# ==========================================
# KELİME SAYISINA GÖRE DEĞERLENDİRME
# ==========================================

kelime_gruplari = [

    (1, 1, "TEK KELİMELİK METİNLER"),

    (2, 2, "İKİ KELİMELİK METİNLER"),

    (3, 5, "3-5 KELİMELİK METİNLER"),

    (6, 10, "6-10 KELİMELİK METİNLER"),

    (11, 15, "11-15 KELİMELİK METİNLER")

]

for alt, ust, baslik in kelime_gruplari:

    veri = sonuclar[
        sonuclar["kelime_sayisi"].between(
            alt, ust
        )
    ]

    degerlendir(veri, baslik)


# ==========================================
# DİL BAZLI PERFORMANS
# ==========================================

for grup in ["genel", "kisa", "uzun"]:

    if grup == "genel":

        veri = sonuclar

    else:

        veri = sonuclar[
            sonuclar["veri_grubu"] == grup
        ]

    print("\n" + "=" * 65)
    print(
        grup.upper(),
        "DİL BAZLI SVM SONUÇLARI"
    )
    print("=" * 65)

    print(
        classification_report(
            veri["gercek_dil"],
            veri["svm_tahmini"],
            labels=DIL_KODLARI,
            target_names=[
                DILLER[d] for d in DIL_KODLARI
            ],
            digits=4,
            zero_division=0
        )
    )

    print("\n" + "=" * 65)
    print(
        grup.upper(),
        "DİL BAZLI HİBRİT SONUÇLARI"
    )
    print("=" * 65)

    print(
        classification_report(
            veri["gercek_dil"],
            veri["hibrit_tahmini"],
            labels=DIL_KODLARI,
            target_names=[
                DILLER[d] for d in DIL_KODLARI
            ],
            digits=4,
            zero_division=0
        )
    )


# ==========================================
# CONFUSION MATRIX
# ==========================================

matris_etiketleri = (
    DIL_KODLARI +
    ["belirsiz", "hata"]
)

for grup in ["genel", "kisa", "uzun"]:

    if grup == "genel":

        veri = sonuclar

    else:

        veri = sonuclar[
            sonuclar["veri_grubu"] == grup
        ]

    for yontem in ["svm", "hibrit"]:

        cm = confusion_matrix(
            veri["gercek_dil"],
            veri[f"{yontem}_tahmini"],
            labels=matris_etiketleri
        )

        cm_df = pd.DataFrame(
            cm,
            index=matris_etiketleri,
            columns=matris_etiketleri
        )

        cm_df = cm_df.loc[DIL_KODLARI]

        print("\n" + "=" * 65)

        print(
            grup.upper(),
            yontem.upper(),
            "CONFUSION MATRIX"
        )

        print("=" * 65)

        print(cm_df.to_string())

        cm_df.to_csv(
            ANA_KLASOR / "data" /
            f"nihai_cm_{grup}_{yontem}.csv",
            encoding="utf-8-sig"
        )


# ==========================================
# SONUÇLARI KAYDET
# ==========================================

ozet = pd.DataFrame(ozet_kayitlari)

ozet.to_csv(
    ANA_KLASOR / "data" /
    "nihai_hibrit_test_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

sonuclar.to_csv(
    ANA_KLASOR / "data" /
    "nihai_hibrit_test_tahminleri.csv",
    index=False,
    encoding="utf-8-sig"
)

hatalar = sonuclar[
    ~sonuclar["hibrit_dogru"]
]

hatalar.to_csv(
    ANA_KLASOR / "data" /
    "nihai_hibrit_test_hatalari.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# GENEL ÖZET TABLOSU
# ==========================================

print("\n" + "=" * 65)
print("NİHAİ KARŞILAŞTIRMA TABLOSU")
print("=" * 65)

print(
    ozet[[
        "grup",
        "metin_sayisi",
        "svm_accuracy",
        "hibrit_accuracy",
        "svm_macro_f1",
        "hibrit_macro_f1",
        "kapsama"
    ]]
    .round(2)
    .to_string(index=False)
)

sure = time.time() - baslangic

print(
    f"\nToplam çalışma süresi: "
    f"{sure:.2f} saniye"
)

print("\nTüm sonuçlar data klasörüne kaydedildi.")

print("\nNİHAİ HİBRİT TEST TAMAMLANDI!")
