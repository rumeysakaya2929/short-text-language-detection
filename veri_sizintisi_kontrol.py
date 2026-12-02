import pandas as pd

train = pd.read_csv("data/train.csv")
dev = pd.read_csv("data/dev.csv")
test = pd.read_csv("data/test.csv")

def normalize(metin):
    return " ".join(str(metin).casefold().split())

train_metin = set(train["sentence"].apply(normalize))
dev_metin = set(dev["sentence"].apply(normalize))
test_metin = set(test["sentence"].apply(normalize))

print("Eğitim - Doğrulama ortak metin:",
      len(train_metin & dev_metin))

print("Eğitim - Test ortak metin:",
      len(train_metin & test_metin))

print("Doğrulama - Test ortak metin:",
      len(dev_metin & test_metin))

print("\nKontrol tamamlandı!")