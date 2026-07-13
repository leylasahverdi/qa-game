import os
import pandas as pd
import json

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)  # Sütun genişliği
pd.set_option('display.max_colwidth', None)  # Hücre içeriği
# 1. Verini yükle
df = pd.read_csv(r"C:\Users\leyla\PycharmProjects\imit_game\imit_game.csv", sep=";")


# 2. Sütun isimlerini Alpaca formatına göre eşle
# Eğer senin sütun isimlerin farklıysa (örn: 'soru', 'cevap'), onları yeniden adlandırıyoruz.
alpaca_data = []

for index, row in df.iterrows():
    entry = {
        "instruction": row['instruction'],  # Modelin ne yapacağı
        "input": row.get('input', ""), # Varsa ek bilgi, yoksa boş string
        "output": row['output']      # Hedef cevap
    }
    alpaca_data.append(entry)

# 3. JSON dosyası olarak kaydet
with open("alpaca_data.json", "w", encoding="utf-8") as f:
    json.dump(alpaca_data, f, ensure_ascii=False, indent=4)

print("Dönüşüm tamamlandı! 'alpaca_data.json' dosyası hazır.")

from datasets import load_dataset

# Yereldeki json dosyasını yükle
dataset = load_dataset("json", data_files="alpaca_data.json")

from huggingface_hub import login

# 1. Giriş yap (token'ı ortam değişkeninden oku: HF_TOKEN)
# Terminalde ayarla:  setx HF_TOKEN "senin_tokenin"  (PowerShell'i yeniden başlat)
login(os.environ["HF_TOKEN"])

# 2. Yereldeki dosyanı yükle (JSON, CSV veya Parquet)
dataset = load_dataset("json", data_files="alpaca_data.json")
# 3. Hugging Face Hub'a gönder
# "kullanici_adin/repo_adi" şeklinde yazmalısın
dataset.push_to_hub("leylasahverdi/alpaca-project")