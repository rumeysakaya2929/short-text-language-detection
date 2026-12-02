import pandas as pd

train = pd.read_csv("data/train.csv")
dev = pd.read_csv("data/dev.csv")
test = pd.read_csv("data/test.csv")

def normalize(metin):
    return " ".join(str(metin).casefold().split())

# Metinleri karşılaştırmak için normalize et
train["kontrol"] = train["sentence"].apply(normalize)
dev["kontrol"] = dev["sentence"].apply(normalize)
test["kontrol"] = test["sentence"].apply(normalize)

# Eğitim metinlerini koru
train_metinler = set(train["kontrol"])

# Eğitimde bulunan metinleri diğerlerinden çıkar
dev_temiz = dev[~dev["kontrol"].isin(train_metinler)].copy()
test_temiz = test[~test["kontrol"].isin(train_metinler)].copy()

# Doğrulama ile test arasında tekrar kalmasın
dev_metinler = set(dev_temiz["kontrol"])
test_temiz = test_temiz[
    ~test_temiz["kontrol"].isin(dev_metinler)
].copy()

# Kontrol sütununu kaldır
train = train.drop(columns=["kontrol"])
dev_temiz = dev_temiz.drop(columns=["kontrol"])
test_temiz = test_temiz.drop(columns=["kontrol"])

# Yeni dosyaları kaydet
train.to_csv("data/train_temiz.csv", index=False)
dev_temiz.to_csv("data/dev_temiz.csv", index=False)
test_temiz.to_csv("data/test_temiz.csv", index=False)

print("Eğitim:", len(train))
print("Doğrulama:", len(dev_temiz))
print("Test:", len(test_temiz))

print("\nÇıkarılan doğrulama metni:",
      len(dev) - len(dev_temiz))

print("Çıkarılan test metni:",
      len(test) - len(test_temiz))

print("\nVeri sızıntısı düzeltildi!")