
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    log_loss
)

# Kalibrasyonlu modeli yükle
model = joblib.load(
    "models/kalibre_svm_modeli.pkl"
)

# Doğrulama verilerini yükle
kisa = pd.read_csv("data/kisa_metinler_temiz.csv")
kisa_dev = kisa[kisa["split"] == "dev"].copy()

uzun_dev = pd.read_csv("data/dev_temiz.csv")

# ECE hesaplama fonksiyonu
def ece_hesapla(guven, dogru, kutu_sayisi=10):

    sinirlar = np.linspace(0, 1, kutu_sayisi + 1)

    ece = 0.0

    for i in range(kutu_sayisi):

        if i == 0:
            maske = (
                (guven >= sinirlar[i]) &
                (guven <= sinirlar[i + 1])
            )
        else:
            maske = (
                (guven > sinirlar[i]) &
                (guven <= sinirlar[i + 1])
            )

        if maske.sum() > 0:

            ort_guven = guven[maske].mean()
            ort_dogruluk = dogru[maske].mean()

            ece += (
                maske.mean() *
                abs(ort_guven - ort_dogruluk)
            )

    return ece

# Kısa ve uzun metinleri ayrı değerlendir
for ad, veri in [
    ("1-2 KELİMELİK METİNLER", kisa_dev),
    ("3-15 KELİMELİK METİNLER", uzun_dev)
]:

    X = veri["sentence"]
    y = veri["lang"].to_numpy()

    olasiliklar = model.predict_proba(X)

    tahminler = model.classes_[
        np.argmax(olasiliklar, axis=1)
    ]

    guven = np.max(olasiliklar, axis=1)

    dogru = (tahminler == y)

    # Accuracy
    accuracy = accuracy_score(y, tahminler)

    # Log Loss
    loss = log_loss(
        y,
        olasiliklar,
        labels=model.classes_
    )

    # Çok sınıflı Brier Score
    gercek = (
        y[:, None] == model.classes_[None, :]
    ).astype(float)

    brier = np.mean(
        np.sum(
            (olasiliklar - gercek) ** 2,
            axis=1
        )
    )

    # ECE
    ece = ece_hesapla(guven, dogru)

    print(f"\n{ad}")

    print("Toplam metin:", len(veri))

    print(f"Accuracy: %{accuracy * 100:.2f}")

    print(f"Ortalama güven: %{guven.mean() * 100:.2f}")

    print(f"Log Loss: {loss:.4f}")

    print(f"Brier Score: {brier:.4f}")

    print(f"ECE: %{ece * 100:.2f}")

    # Güven aralıklarına göre başarı
    print("\nGÜVEN ARALIKLARINA GÖRE BAŞARI")

    for alt, ust in [
        (0.0, 0.50),
        (0.50, 0.70),
        (0.70, 0.90),
        (0.90, 1.00)
    ]:

        if alt == 0:
            maske = (guven >= alt) & (guven <= ust)
        else:
            maske = (guven > alt) & (guven <= ust)

        if maske.sum() > 0:

            print(
                f"%{alt * 100:.0f}-%{ust * 100:.0f} | "
                f"Metin: {maske.sum()} | "
                f"Accuracy: %{dogru[maske].mean() * 100:.2f}"
            )

print("\nKalibrasyon değerlendirmesi tamamlandı!")
