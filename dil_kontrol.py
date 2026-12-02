import pandas as pd

df = pd.read_csv("data/temiz_veri.csv")

# Metinleri karşılaştırmak için standartlaştır
df["kontrol_metni"] = (
    df["sentence"].str.strip().str.casefold()
)

# Aynı metin kaç farklı dilde bulunuyor?
dil_sayilari = df.groupby("kontrol_metni")["lang"].nunique()

# Birden fazla dilde bulunan metinler
ortak_metinler = dil_sayilari[dil_sayilari > 1].index

ortak_df = df[df["kontrol_metni"].isin(ortak_metinler)]

print("Birden fazla dilde bulunan farklı metin sayısı:",
      len(ortak_metinler))

print("Bu metinlere ait toplam satır sayısı:",
      len(ortak_df))

print("\nÖrnek ortak metinler:")

print(
    ortak_df[["sentence", "lang"]]
    .head(20)
    .to_string(index=False)
)