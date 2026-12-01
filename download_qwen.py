
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("Mulai mengunduh processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Mulai mengunduh Qwen2.5-VL...")
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto"
)

print("Download berhasil!")
