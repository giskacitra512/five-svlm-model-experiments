
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

print("Mulai mengunduh processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Mulai mengunduh model...")
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    torch_dtype="auto"
)

print("Download berhasil!")
print("Model:", MODEL_ID)
