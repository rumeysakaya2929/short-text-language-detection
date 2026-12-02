
import joblib
import unicodedata
import re

from pathlib import Path

from hibrit_dil_tespiti import (
    SOZLUK,
    HAM_SOZLUK,
    ORTAK_IFADELER,
    DILLER
)

ANA_KLASOR = Path(__file__).parent

# Optimizasyon sonucunda seçilen eşikler

DEGISTIRME_ESIGI = 0.95
BELIRSIZLIK_ESIGI = 0.50
FARK_ESIGI = 0.20


def normalize(metin):

    metin = unicodedata.normalize(
        "NFC", str(metin)
    )

    metin = metin.replace("İ", "i")

    metin = metin.casefold()

    metin = unicodedata.normalize(
        "NFC", metin
    )

    metin = re.sub(
        r"[^\w\s'’\-]",
        " ",
        metin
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

    olasilik_sozlugu = dict(sonuclar)

    sonuc = {
        "durum": "tahmin",
        "dil": svm_dil,
        "guven": svm_guven * 100,
        "model_tahmini": svm_dil,
        "model_guveni": svm_guven * 100,
        "olasiliklar": sonuclar,
        "olasi_diller": [],
        "ortak_kelime": False,
        "uyari": None,
        "yontem": "SVM"
    }

    # Bilinen ortak ifadeler

    if temiz in ORTAK_IFADELER:

        sonuc.update({
            "durum": "belirsiz",
            "dil": None,
            "guven": None,
            "ortak_kelime": True,
            "olasi_diller": ORTAK_IFADELER[temiz],
            "uyari": "Birden fazla dilde kullanılan ifade.",
            "yontem": "Ortak ifade kontrolü"
        })

        return sonuc

    # Çok kelimeli metinler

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

    ek_adaylar = [
        dil
        for dil, siklik in ham_bilgi.items()
        if siklik >= 5.0
    ]

    adaylar = list(
        dict.fromkeys(
            adaylar + ek_adaylar
        )
    )

    sonuc["olasi_diller"] = adaylar

    # Tek sözlük adayı

    if len(adaylar) == 1:

        sozluk_dili = adaylar[0]

        if sozluk_dili == svm_dil:

            sonuc["yontem"] = (
                "SVM + Sözlük uyumu"
            )

        elif svm_guven < DEGISTIRME_ESIGI:

            sonuc.update({
                "dil": sozluk_dili,
                "guven": None,
                "yontem": "Sözlük destekli tahmin",
                "uyari": (
                    "SVM tahmini sözlük "
                    "bilgisiyle değiştirildi."
                )
            })

        else:

            sonuc.update({
                "durum": "belirsiz",
                "dil": None,
                "guven": None,
                "olasi_diller": [
                    svm_dil, sozluk_dili
                ],
                "yontem": "SVM ve sözlük uyuşmazlığı",
                "uyari": (
                    "Model ve sözlük farklı "
                    "dilleri destekliyor."
                )
            })

        return sonuc

    # Birden fazla sözlük adayı

    sonuc["ortak_kelime"] = True

    sonuc["uyari"] = (
        "Bu kelime birden fazla dilin "
        "sözlüğünde bulunuyor."
    )

    aday_olasiliklari = sorted(
        [
            (
                dil,
                olasilik_sozlugu[dil]
            )
            for dil in adaylar
        ],
        key=lambda x: x[1],
        reverse=True
    )

    birinci = aday_olasiliklari[0]
    ikinci = aday_olasiliklari[1]

    olasilik_farki = (
        birinci[1] - ikinci[1]
    )

    if (
        svm_dil in adaylar
        and svm_guven >= BELIRSIZLIK_ESIGI
        and olasilik_farki >= FARK_ESIGI
    ):

        sonuc["yontem"] = (
            "SVM + Ortak kelime uyarısı"
        )

    else:

        sonuc.update({
            "durum": "belirsiz",
            "dil": None,
            "guven": None,
            "yontem": "Sözlük belirsizlik kontrolü"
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
        "Qué tal",
        "Merhaba",
        "Hello",
        "Hola",
        "Olá",
        "Salam",
        "Hallo",
        "Albert",
        "Leipzig",
        "İşte karşında",
        "Good morning",
        "Guten Morgen",
        "Bugün hava çok güzel",
        "I am going to school"
    ]

    print("OPTİMİZE HİBRİT DİL TESPİTİ")
    print("=" * 60)

    for metin in ornekler:

        sonuc = dil_analizi(metin, model)

        print(f"\nMetin: {metin}")

        if sonuc["durum"] == "hata":

            print(sonuc["mesaj"])

            continue

        print(
            "SVM tahmini:",
            DILLER[sonuc["model_tahmini"]]
        )

        print(
            "SVM güveni:",
            f"%{sonuc['model_guveni']:.2f}"
        )

        if sonuc["durum"] == "belirsiz":

            print("Hibrit sonuç: Belirsiz")

        else:

            print(
                "Hibrit sonuç:",
                DILLER[sonuc["dil"]]
            )

            if sonuc["guven"] is not None:

                print(
                    "SVM güveni:",
                    f"%{sonuc['guven']:.2f}"
                )

            else:

                print(
                    "Hibrit güveni: "
                    "Kalibre edilmemiş"
                )

        if len(sonuc["olasi_diller"]) >= 2:

            print(
                "Olası diller:",
                ", ".join(
                    DILLER[d]
                    for d in sonuc["olasi_diller"]
                )
            )

        if sonuc["uyari"]:

            print("Uyarı:", sonuc["uyari"])

        print("Yöntem:", sonuc["yontem"])

    print("\nOptimize hibrit sistem hazır!")
