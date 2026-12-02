
import joblib

from pathlib import Path

from optimize_hibrit import (
    dil_analizi as temel_dil_analizi,
    normalize,
    SOZLUK,
    HAM_SOZLUK,
    ORTAK_IFADELER,
    DILLER
)

ANA_KLASOR = Path(__file__).parent

# İki kelimelik sistem için seçilen eşikler

IKI_KELIME_ESIGI = 0.70
MAKSIMUM_ADAY = 3


def kelime_adaylari(kelime):

    bilgi = SOZLUK.get(kelime)

    if bilgi is None:
        return set()

    adaylar = set(
        bilgi["diller"].split(", ")
    )

    ham = HAM_SOZLUK.get(kelime, {})

    for dil, siklik in ham.items():

        if siklik >= 5.0:

            adaylar.add(dil)

    return adaylar


def eski_dil_analizi(metin, model):

    # Mevcut optimize hibrit sistemi çalıştır

    sonuc = temel_dil_analizi(
        metin, model
    )

    if sonuc["durum"] == "hata":
        return sonuc

    temiz = normalize(metin)

    kelimeler = temiz.split()

    # Tek kelimelik sistem aynen korunur.
    # Üç ve üzeri kelimelerde SVM kullanılır.

    if len(kelimeler) != 2:
        return sonuc

    # Bilinen ortak ifadeleri koru

    if temiz in ORTAK_IFADELER:
        return sonuc

    kelime1, kelime2 = kelimeler

    aday1 = kelime_adaylari(kelime1)
    aday2 = kelime_adaylari(kelime2)

    kesisim = aday1 & aday2

    # Ek analiz bilgileri

    sonuc["kelime_adaylari"] = {
        kelime1: sorted(aday1),
        kelime2: sorted(aday2)
    }

    sonuc["sozluk_kesisimi"] = sorted(
        kesisim
    )

    # Eksik sözlük bilgisi

    if not aday1 or not aday2:

        sonuc["yontem"] = (
            "SVM - Eksik sözlük bilgisi"
        )

        return sonuc

    # Kesişim bulunamadı

    if not kesisim:

        sonuc["yontem"] = (
            "SVM - Sözlük kesişimi yok"
        )

        return sonuc

    # Birden fazla ortak dil adayı

    if len(kesisim) > 1:

        sonuc.update({
            "ortak_kelime": True,
            "olasi_diller": sorted(kesisim),
            "uyari": (
                "Bu ifadenin kelimeleri birden "
                "fazla dilde bulunuyor. "
                "İfade ortak olabilir."
            ),
            "yontem": (
                "SVM + Ortak ifade adayı"
            )
        })

        if sonuc["model_tahmini"] not in kesisim:

            sonuc["uyari"] += (
                " SVM tahmini sözlük "
                "adaylarıyla uyuşmuyor."
            )

        return sonuc

    # Tek ortak dil adayı

    sozluk_dili = next(iter(kesisim))

    svm_dil = sonuc["model_tahmini"]

    svm_guven = (
        sonuc["model_guveni"] / 100
    )

    sonuc["olasi_diller"] = [
        sozluk_dili
    ]

    # SVM ve sözlük uyumluysa

    if sozluk_dili == svm_dil:

        sonuc["yontem"] = (
            "SVM + İki kelime sözlük uyumu"
        )

        return sonuc

    # Çok geniş dil adayına sahip kelimeler

    if (
        len(aday1) > MAKSIMUM_ADAY
        or len(aday2) > MAKSIMUM_ADAY
    ):

        sonuc.update({
            "olasi_diller": [
                svm_dil, sozluk_dili
            ],
            "uyari": (
                "Sözlük adayları çok geniş. "
                "SVM tahmini korundu."
            ),
            "yontem": (
                "SVM - Geniş sözlük adayları"
            )
        })

        return sonuc

    # Düşük güvenli SVM tahminini değiştir

    if svm_guven < IKI_KELIME_ESIGI:

        sonuc.update({
            "dil": sozluk_dili,
            "guven": None,
            "uyari": (
                "SVM tahmini iki kelimenin "
                "ortak sözlük bilgisiyle "
                "değiştirildi."
            ),
            "yontem": (
                "İki kelime sözlük destekli tahmin"
            )
        })

    # Yüksek güvenli uyuşmazlık

    else:

        sonuc.update({
            "olasi_diller": [
                svm_dil, sozluk_dili
            ],
            "uyari": (
                "SVM ve sözlük farklı dilleri "
                "destekliyor. Tahmin kesin "
                "olarak değerlendirilmemelidir."
            ),
            "yontem": (
                "SVM + Sözlük uyuşmazlığı uyarısı"
            )
        })

    return sonuc




def dil_analizi(metin, model):

    sonuc = eski_dil_analizi(metin, model)

    if sonuc["durum"] == "hata":
        return sonuc

    olasiliklar = dict(sonuc["olasiliklar"])

    if (
        sonuc.get("ortak_kelime", False)
        or sonuc["durum"] == "belirsiz"
        or len(sonuc.get("olasi_diller", [])) > 1
        or sonuc.get("dil") not in olasiliklar
    ):
        secilen_dil = max(
            olasiliklar,
            key=olasiliklar.get
        )
        sonuc["yontem"] = "SVM - Tek dil tahmini"

    else:
        secilen_dil = sonuc["dil"]

    if secilen_dil != sonuc["model_tahmini"]:
        yuzde = None
    else:
        yuzde = float(olasiliklar[secilen_dil]) * 100

    sonuc.update({
        "durum": "tahmin",
        "dil": secilen_dil,
        "guven": yuzde,
        "olasi_diller": [secilen_dil],
        "ortak_kelime": False,
        "uyari": None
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
        "Amigo",
        "Die",
        "Yer",
        "Su",
        "Por favor",
        "Sağ ol",
        "Qué tal",
        "Mi amor",
        "Te amo",
        "Meu amor",
        "Get out!",
        "Sana da.",
        "Hallo Hallo!",
        "We do.",
        "Good morning",
        "Guten Morgen",
        "Buenos días",
        "Sabahınız xeyir",
        "Necəsən dostum",
        "Çox gözəl",
        "Albert Einstein",
        "New York",
        "Los Angeles",
        "Bugün hava çok güzel",
        "I am going to school"
    ]

    print("BİRLEŞTİRİLMİŞ HİBRİT DİL TESPİTİ")
    print("=" * 65)

    for metin in ornekler:

        sonuc = dil_analizi(metin, model)

        print("\n" + "-" * 65)
        print("Metin:", metin)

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

    print(
        "\nBirleştirilmiş hibrit sistem hazır!"
    )
