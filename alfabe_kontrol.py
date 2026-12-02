import pandas as pd
import unicodedata

df = pd.read_csv("data/temiz_veri.csv")

def latin_disi_harf_var_mi(metin):
    for karakter in str(metin):
        if karakter.isalpha():
            ad = unicodedata.name(karakter, "")
            if "LATIN" not in ad:
                return True
    return False

df["latin_disi"] = df["sentence"].apply(
    latin_disi_harf_var_mi
)

print("Toplam metin:", len(df))

print("\nLatin dışı harf içeren metin sayısı:")
print(df["latin_disi"].sum())

print("\nDillere göre dağılım:")
print(
    df.groupby("lang")["latin_disi"].sum()
)

print("\nİlk 15 örnek:")
print(
    df[df["latin_disi"]][["sentence", "lang"]]
    .head(15)
    .to_string(index=False)
)