import csv
from pathlib import Path

diller = ["tr", "az", "en", "de", "es", "pt"]

hedef = 20000
sayac = {dil: 0 for dil in diller}

giris = Path("data/mcv_text_lid.tsv")
cikis = Path("data/secili_diller.csv")

with open(giris, "r", encoding="utf-8-sig", newline="") as kaynak:
    okuyucu = csv.DictReader(kaynak, delimiter="\t")

    with open(cikis, "w", encoding="utf-8-sig", newline="") as hedef_dosya:
        yazici = csv.writer(hedef_dosya)
        yazici.writerow(["sentence", "lang", "split"])

        for satir in okuyucu:
            dil = satir["lang"]
            metin = satir["sentence"].strip()

            if dil not in diller:
                continue

            if sayac[dil] >= hedef:
                continue

            kelime_sayisi = len(metin.split())

            if 3 <= kelime_sayisi <= 15:
                yazici.writerow([metin, dil, satir["split"]])
                sayac[dil] += 1

            if all(sayac[d] >= hedef for d in diller):
                break

print("\nVeri toplama tamamlandı!")

for dil, adet in sayac.items():
    print(f"{dil}: {adet} metin")

print("\nDosya:", cikis)