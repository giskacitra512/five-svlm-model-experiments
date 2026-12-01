
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "openbmb/MiniCPM-V-4.6"

print("Mulai mengunduh processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Mulai mengunduh MiniCPM-V 4.6...")

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    device_map="auto",
    dtype="auto"
)

print("\nDownload berhasil!")
print("Model:", MODEL_ID)
