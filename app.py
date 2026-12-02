
import streamlit as st
import joblib
import html
import math
from pathlib import Path
from nihai_hibrit import dil_analizi, normalize

st.set_page_config(
    page_title="LinguaDetect",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# TASARIM
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #FFFFFF;
    color: #233D60;
}

html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

.block-container {
    max-width: 1100px;
    padding-top: 3rem;
    padding-bottom: 2rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    display: none;
}

#MainMenu, footer {
    visibility: hidden;
}

/* ÜST BAŞLIK */

.brand {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 22px 26px;
    background: rgba(214, 226, 241, 0.85);
    border: 1px solid rgba(255,255,255,0.4);
    border-radius: 25px;
    margin-bottom: 25px;
}

.brand-icon {
    width: 56px;
    height: 56px;
    border-radius: 18px;
    background: #365B91;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 15px #365B9133;
}

.brand-name {
    color: #233D60;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.5px;
}

.brand-subtitle {
    color: #607A9E;
    font-size: 13px;
    margin-top: 2px;
}

/* ANA KARTLAR */

[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: #E5EDF7;
    border-radius: 28px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid rgba(255,255,255,0.65);
    box-shadow: 0 12px 35px rgba(54,91,145,0.08);
}

[data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 12px;
}

.panel-title {
    color: #233D60;
    font-size: 19px;
    font-weight: 700;
    margin: 5px 0 15px;
}

/* METİN GİRİŞİ */

.stTextArea textarea {
    background: #D6E2F1 !important;
    color: #233D60 !important;
    border: none !important;
    border-radius: 20px !important;
    padding: 18px !important;
    font-size: 17px !important;
    line-height: 1.7;
    box-shadow: inset 0 2px 8px #365B9109;
}

.stTextArea textarea::placeholder {
    color: #8197B3 !important;
}

[data-baseweb="textarea"] {
    border: none !important;
    background: transparent !important;
    border-radius: 20px !important;
}

.counter {
    color: #607A9E;
    font-size: 12px;
    padding: 2px 4px;
}

/* BUTONLAR */

.stButton > button {
    border-radius: 50px !important;
    transition: all 0.2s ease;
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(
        110deg, #365B91, #527CB3
    );
    color: white !important;
    border: none !important;
    min-height: 52px;
    font-size: 16px;
    box-shadow: 0 6px 16px #365B9133;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(
        110deg, #294B7B, #426DA6
    );
    transform: translateY(-2px);
    box-shadow: 0 9px 20px #365B9144;
}

.stButton > button[kind="secondary"] {
    background: #D6E2F1;
    color: #365B91 !important;
    border: 1px solid #C3D4E8;
    font-size: 12px;
    min-height: 36px;
}

.stButton > button[kind="secondary"]:hover {
    background: #C3D4E8;
    border-color: #7299CB;
    transform: translateY(-1px);
}

.example-title {
    color: #607A9E;
    font-size: 12px;
    margin: 12px 0 4px;
}

/* SONUÇ PANELİ */

.result-center {
    text-align: center;
    padding: 10px 0 15px;
}

.language-name {
    color: #233D60;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-top: 10px;
}

.native-name {
    color: #607A9E;
    font-size: 14px;
    margin-top: 3px;
}

.method-label {
    display: inline-block;
    background: #D6E2F1;
    color: #365B91;
    padding: 8px 15px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 600;
    margin-top: 14px;
}

.empty-result {
    text-align: center;
    padding: 65px 10px;
}

.empty-icon {
    width: 95px;
    height: 95px;
    border-radius: 50%;
    background: #D6E2F1;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 20px;
}

.empty-title {
    color: #365B91;
    font-size: 19px;
    font-weight: 600;
}

.empty-subtitle {
    color: #8197B3;
    font-size: 13px;
    margin-top: 7px;
}

/* ORTAK DİL VE UYARILAR */

.notice {
    background: #E9DFC8;
    color: #80622F;
    border-radius: 15px;
    padding: 12px 15px;
    text-align: center;
    font-size: 13px;
    margin: 10px 0;
}

.candidate-list {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin: 12px 0;
}

.candidate {
    background: #D6E2F1;
    color: #365B91;
    border-radius: 30px;
    padding: 8px 16px;
    font-size: 13px;
    font-weight: 600;
}

/* TEKNİK DETAYLAR */

[data-testid="stExpander"] {
    background: #D6E2F1;
    border: 1px solid #C3D4E8;
    border-radius: 18px;
}

[data-testid="stExpander"] summary {
    color: #365B91 !important;
    font-size: 13px;
}

.detail-row {
    display: flex;
    justify-content: space-between;
    gap: 15px;
    padding: 10px 0;
    border-bottom: 1px solid #C3D4E8;
    color: #607A9E;
    font-size: 12px;
}

.detail-value {
    color: #233D60;
    font-weight: 600;
    text-align: right;
}

.probability-item {
    margin: 13px 0;
}

.probability-top {
    display: flex;
    justify-content: space-between;
    color: #365B91;
    font-size: 12px;
    margin-bottom: 6px;
}

.probability-track {
    height: 7px;
    border-radius: 20px;
    background: #C3D4E8;
    overflow: hidden;
}

.probability-fill {
    height: 100%;
    border-radius: 20px;
}

/* ALT BÖLÜM */

.language-strip {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin-top: 30px;
}

.language-chip {
    background: #E5EDF7;
    color: #365B91;
    border-radius: 30px;
    padding: 9px 17px;
    font-size: 12px;
    font-weight: 600;
    box-shadow: 0 3px 8px #365B9108;
}

.footer-text {
    text-align: center;
    color: #607A9E;
    font-size: 11px;
    margin-top: 20px;
}

.stButton > button[kind=primary] p { font-size: 22px !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# YARDIMCI FONKSİYONLAR
# ==========================================

def html_goster(icerik):
    temiz_html = "\n".join(
        satir.strip()
        for satir in icerik.splitlines()
        if satir.strip()
    )

    st.markdown(
        temiz_html,
        unsafe_allow_html=True
    )


def guvenli(deger):
    return html.escape(str(deger))


# ==========================================
# MODEL
# ==========================================

@st.cache_resource
def model_yukle():

    yol = (
        Path(__file__).parent
        / "models"
        / "kalibre_svm_modeli.pkl"
    )

    return joblib.load(yol)


model = model_yukle()


# ==========================================
# DİLLER
# ==========================================

diller = {
    "tr": "Türkçe",
    "az": "Azerbaycanca",
    "en": "İngilizce",
    "de": "Almanca",
    "es": "İspanyolca",
    "pt": "Portekizce"
}

yerel_adlar = {
    "tr": "Türkçe",
    "az": "Azərbaycan dili",
    "en": "English",
    "de": "Deutsch",
    "es": "Español",
    "pt": "Português"
}


# ==========================================
# OTURUM DURUMU
# ==========================================

if "analiz_sonucu" not in st.session_state:
    st.session_state.analiz_sonucu = None

if "analiz_metni" not in st.session_state:
    st.session_state.analiz_metni = ""

if "metin_girisi" not in st.session_state:
    st.session_state.metin_girisi = ""


def ornek_sec(metin):

    st.session_state.metin_girisi = metin
    st.session_state.analiz_sonucu = None


def metni_temizle():

    st.session_state.metin_girisi = ""
    st.session_state.analiz_sonucu = None
    st.session_state.analiz_metni = ""


# ==========================================
# ÜST BAŞLIK
# ==========================================

html_goster("""
<div class="brand">

    <div class="brand-icon">

        <svg width="32" height="32"
             viewBox="0 0 24 24"
             fill="none"
             stroke="white"
             stroke-width="1.6">

            <circle cx="12" cy="12" r="9"/>
            <ellipse cx="12" cy="12" rx="4" ry="9"/>
            <path d="M3 12h18"/>
            <path d="M5 7h14"/>
            <path d="M5 17h14"/>

        </svg>

    </div>

    <div>

        <div class="brand-name">
            LinguaDetect.
        </div>

        <div class="brand-subtitle">
            Akıllı dil tespit sistemi
        </div>

    </div>

</div>
""")


# ==========================================
# ANA YERLEŞİM
# ==========================================

sol, sag = st.columns(
    [1, 1],
    gap="large"
)


# ==========================================
# SOL PANEL
# ==========================================

with sol:

    with st.container(border=True):

        html_goster("""
        <div class="panel-title">
            Metin girişi
        </div>
        """)

        if st.session_state.pop("metin_temizlenecek", False):
            st.session_state.metin_girisi = ""

        metin = st.text_area(
            "Analiz edilecek metin",
            placeholder="Bir kelime veya kısa cümle yazın...",
            height=190,
            max_chars=1000,
            label_visibility="collapsed",
            key="metin_girisi"
        )

        temiz_metin = metin.strip()

        kelime = len(
            normalize(temiz_metin).split()
        )

        sayac, temizle = st.columns([4, 1.4])

        with sayac:

            renk = (
                "#B45353"
                if kelime > 15
                else "#607A9E"
            )

            html_goster(f"""
            <div class="counter"
                 style="color:{renk};">

                {kelime} / 15 kelime

            </div>
            """)

        with temizle:

            st.button(
                "Sil",
                icon=":material/delete:",
                on_click=metni_temizle,
                use_container_width=True
            )

        analiz_et = st.button(
            "Dili keşfet",
            icon=":material/auto_awesome:",
            type="primary",
            use_container_width=True
        )

        if analiz_et:

            st.session_state.analiz_sonucu = None

            if not temiz_metin:

                st.error("Bir metin girin.")

            elif not any(
                c.isalpha() for c in temiz_metin
            ):

                st.error("Metin harf içermelidir.")

            elif kelime > 15:

                st.warning(
                    "En fazla 15 kelime girebilirsiniz."
                )

            else:

                sonuc = dil_analizi(
                    temiz_metin,
                    model
                )

                if sonuc["durum"] == "hata":

                    st.error(sonuc["mesaj"])

                else:

                    st.session_state.analiz_sonucu = sonuc
                    st.session_state.analiz_metni = temiz_metin
                    st.session_state.metin_temizlenecek = True
                    st.rerun()

        html_goster("""
        <div class="example-title">
            Örnek metinler
        </div>
        """)

        ornekler = [
            "Merhaba",
            "Good morning",
            "Por favor",
            "Çox gözəl",
            "Guten Morgen",
            "Despacito"
        ]

        sutunlar = st.columns(3)

        for i, ornek in enumerate(ornekler):

            with sutunlar[i % 3]:

                st.button(
                    ornek,
                    key=f"ornek_{i}",
                    on_click=ornek_sec,
                    args=(ornek,),
                    use_container_width=True
                )


# ==========================================
# SONUCU HAZIRLA
# ==========================================

analiz = st.session_state.analiz_sonucu

analiz_kelime = len(
    normalize(st.session_state.analiz_metni).split()
)


# ==========================================
# SAĞ PANEL
# ==========================================

with sag:

    with st.container(border=True):

        html_goster("""
        <div class="panel-title">
            Analiz sonucu
        </div>
        """)

        if analiz is None:

            html_goster("""
            <div class="empty-result">

                <div class="empty-icon">

                    <svg width="45" height="45"
                         viewBox="0 0 24 24"
                         fill="none"
                         stroke="#7299CB"
                         stroke-width="1.5">

                        <circle cx="12" cy="12" r="9"/>
                        <ellipse cx="12" cy="12"
                                 rx="4" ry="9"/>
                        <path d="M3 12h18"/>

                    </svg>

                </div>

                <div class="empty-title">
                    Analize hazır
                </div>

                <div class="empty-subtitle">
                    Bir metin girerek başlayın.
                </div>

            </div>
            """)

        else:

            durum = analiz["durum"]
            tahmin = analiz.get("dil")
            guven = analiz.get("guven")
            olasi = analiz.get("olasi_diller", [])
            ortak = analiz.get("ortak_kelime", False)
            uyari = analiz.get("uyari")
            yontem = analiz.get("yontem", "SVM")

            model_tahmini = analiz.get(
                "model_tahmini"
            )

            model_guveni = analiz.get(
                "model_guveni", 0
            )

            model_dili = diller.get(
                model_tahmini, "-"
            )

            olasiliklar = analiz.get(
                "olasiliklar", []
            )


            # ==============================
            # BELİRSİZ SONUÇ
            # ==============================


            if ortak and len(olasi) > 1:

                baslik = (
                    "Ortak kelime"
                    if analiz_kelime == 1
                    else "Ortak ifade"
                )

                html_goster(f"""
                <div class="result-center">

                    <div class="language-name">
                        {baslik}
                    </div>

                    <div class="native-name">
                        {len(olasi)} olası dil
                    </div>

                </div>
                """)

                olasilik_sozlugu = dict(olasiliklar)

                sirali_adaylar = sorted(
                    set(olasi),
                    key=lambda kod: olasilik_sozlugu.get(kod, 0),
                    reverse=True
                )

                for kod in sirali_adaylar:

                    yuzde = float(
                        olasilik_sozlugu.get(kod, 0)
                    ) * 100

                    dil_adi = diller.get(kod, kod)
                    yerel_ad = yerel_adlar.get(kod, "")

                    html_goster(f"""
                    <div style="
                        background:#E5EDF7;
                        border-radius:20px;
                        padding:20px;
                        margin-bottom:14px;
                    ">

                        <div style="
                            display:flex;
                            justify-content:space-between;
                            align-items:center;
                        ">

                            <div>

                                <div style="
                                    font-size:23px;
                                    font-weight:700;
                                    color:#233D60;
                                ">
                                    {guvenli(dil_adi)}
                                </div>

                                <div style="
                                    color:#607A9E;
                                    font-size:13px;
                                ">
                                    {guvenli(yerel_ad)}
                                    · {guvenli(kod.upper())}
                                </div>

                            </div>

                            <div style="
                                font-size:25px;
                                font-weight:700;
                                color:#365B91;
                            ">
                                %{yuzde:.2f}
                            </div>

                        </div>

                        <div style="
                            background:#C8D8EB;
                            height:10px;
                            border-radius:20px;
                            margin-top:15px;
                            overflow:hidden;
                        ">

                            <div style="
                                width:{yuzde:.2f}%;
                                height:100%;
                                background:linear-gradient(
                                    90deg,#365B91,#7299CB
                                );
                                border-radius:20px;
                            ">
                            </div>

                        </div>

                    </div>
                    """)

                html_goster("""
                <div style="
                    text-align:center;
                    color:#607A9E;
                    font-size:12px;
                    margin:12px 0;
                ">
                    Yüzdeler SVM tahmin olasılıklarıdır.
                </div>
                """)

            elif durum == "belirsiz":

                html_goster("""
                <div class="result-center">

                    <div class="language-name">
                        Dil belirsiz
                    </div>

                    <div class="native-name">
                        Kesin bir dil belirlenemedi.
                    </div>

                </div>
                """)

                olasilik_sozlugu = dict(olasiliklar)

                for kod in olasi:

                    yuzde = float(
                        olasilik_sozlugu.get(kod, 0)
                    ) * 100

                    html_goster(f"""
                    <div class="detail-row">

                        <span>
                            {guvenli(diller.get(kod, kod))}
                        </span>

                        <span class="detail-value">
                            %{yuzde:.2f}
                        </span>

                    </div>
                    """)

                html_goster("""
                <div class="notice">
                    Daha uzun bir metin deneyin.
                </div>
                """)

            elif durum == "tahmin":

                dil_adi = diller.get(
                    tahmin, tahmin
                )

                yerel_ad = yerel_adlar.get(
                    tahmin, ""
                )


                # SÖZLÜK DESTEKLİ TAHMİN

                if guven is None:

                    html_goster(f"""
                    <div class="result-center">

                        <svg width="145" height="145"
                             viewBox="0 0 140 140">

                            <circle
                                cx="70" cy="70" r="56"
                                fill="#D6E2F1"
                                stroke="#7299CB"
                                stroke-width="6"
                            />

                            <g fill="none"
                               stroke="#365B91"
                               stroke-width="2.5"
                               stroke-linejoin="round">

                                <path d="
                                    M70 54
                                    C58 45 46 46 38 50
                                    L38 85
                                    C49 81 60 82 70 91
                                    Z
                                "/>

                                <path d="
                                    M70 54
                                    C82 45 94 46 102 50
                                    L102 85
                                    C91 81 80 82 70 91
                                    Z
                                "/>

                            </g>

                        </svg>

                        <div class="language-name">
                            {guvenli(dil_adi)}
                        </div>

                        <div class="native-name">
                            {guvenli(yerel_ad)}
                            · {guvenli(tahmin.upper())}
                        </div>

                        <div class="method-label">
                            Sözlük destekli tahmin
                        </div>

                    </div>
                    """)


                # NORMAL SVM TAHMİNİ

                else:

                    guven = float(guven)

                    cevre = 2 * math.pi * 56

                    doluluk = (
                        cevre * guven / 100
                    )

                    html_goster(f"""
                    <div class="result-center">

                        <svg width="155" height="155"
                             viewBox="0 0 140 140">

                            <circle
                                cx="70" cy="70" r="56"
                                fill="none"
                                stroke="#D6E2F1"
                                stroke-width="11"
                            />

                            <circle
                                cx="70" cy="70" r="56"
                                fill="none"
                                stroke="#7299CB"
                                stroke-width="11"
                                stroke-linecap="round"
                                stroke-dasharray="
                                    {doluluk:.2f}
                                    {cevre:.2f}
                                "
                                transform="rotate(-90 70 70)"
                            />

                            <text
                                x="70" y="70"
                                text-anchor="middle"
                                font-size="29"
                                font-weight="800"
                                fill="#233D60">

                                %{guven:.1f}

                            </text>

                            <text
                                x="70" y="88"
                                text-anchor="middle"
                                font-size="11"
                                fill="#607A9E">

                                SVM güveni

                            </text>

                        </svg>

                        <div class="language-name">
                            {guvenli(dil_adi)}
                        </div>

                        <div class="native-name">
                            {guvenli(yerel_ad)}
                            · {guvenli(tahmin.upper())}
                        </div>

                    </div>
                    """)

                    if ortak:

                        html_goster("""
                        <div class="notice">
                            Birden fazla dilde bulunabilir.
                        </div>
                        """)

                    elif uyari:

                        html_goster("""
                        <div class="notice">
                            Model ve sözlük uyuşmuyor.
                        </div>
                        """)

                    elif guven < 50:

                        html_goster("""
                        <div class="notice">
                            Düşük güvenli tahmin.
                        </div>
                        """)

                    alternatifler = [
                        kod for kod in olasi
                        if kod != tahmin
                    ]

                    if alternatifler:

                        aday_html = """
                        <div style="
                            text-align:center;
                            color:#607A9E;
                            font-size:12px;
                        ">
                            Alternatif dil adayları
                        </div>

                        <div class="candidate-list">
                        """

                        for kod in alternatifler:

                            aday_html += f"""
                            <div class="candidate">
                                {guvenli(diller.get(kod, kod))}
                            </div>
                            """

                        aday_html += "</div>"

                        html_goster(aday_html)


            # ==============================
            # ANALİZ DETAYLARI
            # ==============================

            with st.expander(
                "Analiz detayları",
                expanded=False,
                icon=":material/analytics:"
            ):

                html_goster(f"""
                <div class="detail-row">

                    <span>Yöntem</span>

                    <span class="detail-value">
                        {guvenli(yontem)}
                    </span>

                </div>

                <div class="detail-row">

                    <span>İlk SVM tahmini</span>

                    <span class="detail-value">
                        {guvenli(model_dili)}
                    </span>

                </div>

                <div class="detail-row">

                    <span>SVM güveni</span>

                    <span class="detail-value">
                        %{model_guveni:.2f}
                    </span>

                </div>
                """)

                if guven is None and durum == "tahmin":

                    st.caption(
                        "Hibrit güven yüzdesi hesaplanmamıştır."
                    )

                if uyari:

                    st.caption(uyari)

                st.markdown(
                    "**SVM dil olasılıkları**"
                )

                for kod, olasilik in olasiliklar:

                    yuzde = float(olasilik) * 100

                    dil_adi = diller.get(
                        kod, kod
                    )

                    renk = (
                        "#365B91"
                        if kod == model_tahmini
                        else "#91AFD3"
                    )

                    html_goster(f"""
                    <div class="probability-item">

                        <div class="probability-top">

                            <span>
                                {guvenli(dil_adi)}
                            </span>

                            <span>
                                %{yuzde:.2f}
                            </span>

                        </div>

                        <div class="probability-track">

                            <div
                                class="probability-fill"
                                style="
                                width:{yuzde:.2f}%;
                                background:{renk};
                                ">
                            </div>

                        </div>

                    </div>
                    """)

                st.caption(
                    "Olasılıklar sözlük müdahalesinden "
                    "önceki SVM modeline aittir."
                )

                if analiz_kelime <= 2:

                    st.caption(
                        "Kısa metinlerde yüksek güven "
                        "kesin doğruluk anlamına gelmez."
                    )


# ==========================================
# DESTEKLENEN DİLLER
# ==========================================

etiketler = '<div class="language-strip">'

for kod, ad in diller.items():

    etiketler += f"""
    <div class="language-chip">
        {kod.upper()} · {guvenli(ad)}
    </div>
    """

etiketler += "</div>"

html_goster(etiketler)


# ==========================================
# ALT BİLGİ
# ==========================================

html_goster("""
<div class="footer-text">
    LinguaDetect · 6 dil · 1–15 kelime
</div>
""")
