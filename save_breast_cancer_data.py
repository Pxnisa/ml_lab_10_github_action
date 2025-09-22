# save_breast_cancer_data.py
import pandas as pd
from sklearn.datasets import load_breast_cancer

# โหลด dataset
data = load_breast_cancer(as_frame=True)
df = data.frame

# สร้างโฟลเดอร์ datasets ถ้ายังไม่มี
import os
os.makedirs("datasets", exist_ok=True)

# เซฟลง CSV
df.to_csv("datasets/breast_cancer.csv", index=False)
print("Saved to datasets/breast_cancer.csv")
