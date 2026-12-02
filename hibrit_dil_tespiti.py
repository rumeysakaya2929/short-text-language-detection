
import pandas as pd
import joblib
import unicodedata
import re
import json

from pathlib import Path

ANA_KLASOR = Path(__file__).parent

DILLER = {
    "tr": "Türkçe",
    "az": "Azerbaycanca",
    "en": "İngilizce",
    "de": "Almanca",
    "es": "İspanyolca",
    "pt": "Portekizce"
}

ORTAK_IFADELER = {
    "por favor": ["es", "pt"],
    "sağ ol": ["tr", "az"]
}

# Sözlükleri yükle
df = pd.read_csv(
    ANA_KLASOR / "data" /
    "gelismis_kelime_sozlugu.csv",
    keep_default_na=False
)

SOZLUK = df.set_index(
    "kelime"
).to_dict("index")

ham_df = pd.read_csv(
    ANA_KLASOR / "data" /
    "alti_dil_sozlugu.csv",
    keep_default_na=False
)

HAM_SOZLUK = {}

for kelime, dil, siklik in ham_df[
    ["kelime", "dil", "siklik"]
].itertuples(index=False, name=None):

    HAM_SOZLUK.setdefault(
        kelime, {}
    )[dil] = siklik


def normalize(metin):

    metin = unicodedata.normalize(
        "NFC", metin
    ).casefold()

    metin = re.sub(
        r"[^\w\s]", " ", metin
    )

    return " ".join(metin.split())


def dil_analizi(metin, model):

    temiz = normalize(metin)

    if not temiz or not any(
        c.isalpha() for c in temiz
    ):
        return {
            "durum": "hata",
            "mesaj": "Geçerli bir metin giriniz."
        }

    kelimeler = temiz.split()

    if len(kelimeler) > 15:
        return {
            "durum": "hata",
            "mesaj": "En fazla 15 kelime giriniz."
        }

    olasiliklar = model.predict_proba(
        [metin]
    )[0]

    sonuclar = sorted(
        zip(model.classes_, olasiliklar),
        key=lambda x: x[1],
        reverse=True
    )

    svm_dil = sonuclar[0][0]
    svm_guven = float(sonuclar[0][1])

    sonuc = {
        "durum": "tahmin",
        "dil": svm_dil,
        "guven": svm_guven * 100,
        "model_tahmini": svm_dil,
        "model_guveni": svm_guven * 100,
        "olasiliklar": sonuclar,
        "yontem": "SVM"
    }

    # Bilinen ortak ifadeler
    if temiz in ORTAK_IFADELER:

        sonuc.update({
            "durum": "belirsiz",
            "olasi_diller": ORTAK_IFADELER[temiz],
            "dil": None,
            "guven": None,
            "yontem": "Ortak ifade kontrolü"
        })

        return sonuc

    # Çok kelimeli metinlerde SVM
    if len(kelimeler) >= 2:
        return sonuc

    kelime = kelimeler[0]

    bilgi = SOZLUK.get(kelime)

    if bilgi is None:
        return sonuc

    adaylar = bilgi["diller"].split(", ")

    ham_bilgi = HAM_SOZLUK.get(
        kelime, {}
    )

    # Ham sözlükteki güçlü adayları koru.
    # Böylece "die" gibi kelimeler tamamen
    # tek dile indirgenmez.
    ek_adaylar = [
        dil
        for dil, siklik in ham_bilgi.items()
        if siklik >= 5.0
    ]

    adaylar = list(
        dict.fromkeys(adaylar + ek_adaylar)
    )

    # Birden fazla olası dil
    if len(adaylar) >= 2:

        sonuc.update({
            "durum": "belirsiz",
            "olasi_diller": adaylar,
            "dil": None,
            "guven": None,
            "yontem": "Sözlük belirsizlik kontrolü"
        })

        return sonuc

    sozluk_dili = adaylar[0]

    # SVM ve sözlük aynı dili destekliyor
    if sozluk_dili == svm_dil:

        sonuc["yontem"] = "SVM + Sözlük uyumu"

        return sonuc

    # Sözlük ve model farklı sonuç veriyor
    if svm_guven < 0.85:

        sonuc.update({
            "dil": sozluk_dili,
            "guven": None,
            "yontem": "Sözlük destekli tahmin"
        })

    else:

        sonuc.update({
            "durum": "belirsiz",
            "olasi_diller": [
                svm_dil, sozluk_dili
            ],
            "dil": None,
            "guven": None,
            "yontem": "SVM ve sözlük uyuşmazlığı"
        })

    return sonuc


if __name__ == "__main__":

    model = joblib.load(
        ANA_KLASOR / "models" /
        "kalibre_svm_modeli.pkl"
    )

    ornekler = [
        "Despacito",
        "Gracias",
        "Awesome",
        "Sorry",
        "Tchau",
        "Naber",
        "Casa",
        "Amor",
        "Amigo",
        "Die",
        "No",
        "Yer",
        "Yaz",
        "Su",
        "Por favor",
        "Sağ ol",
        "Merhaba",
        "Hello",
        "Hola",
        "Olá",
        "Salam",
        "Hallo",
        "Good morning",
        "Guten Morgen",
        "Bugün hava çok güzel",
        "I am going to school"
    ]

    print("HİBRİT DİL TESPİTİ")
    print("=" * 55)

    for metin in ornekler:

        sonuc = dil_analizi(metin, model)

        print(f"\nMetin: {metin}")

        print(
            "SVM tahmini:",
            DILLER[sonuc["model_tahmini"]]
        )

        print(
            "SVM güveni:",
            f"%{sonuc['model_guveni']:.2f}"
        )

        if sonuc["durum"] == "belirsiz":

            diller = [
                DILLER[d]
                for d in sonuc["olasi_diller"]
            ]

            print(
                "Hibrit sonuç: Belirsiz"
            )

            print(
                "Olası diller:",
                ", ".join(diller)
            )

        else:

            print(
                "Hibrit sonuç:",
                DILLER[sonuc["dil"]]
            )

            if sonuc["guven"] is not None:

                print(
                    "Güven:",
                    f"%{sonuc['guven']:.2f}"
                )

            else:

                print(
                    "Güven: Kalibre edilmemiş"
                )

        print(
            "Yöntem:",
            sonuc["yontem"]
        )

    print("\nHibrit sistem kontrolü tamamlandı!")
