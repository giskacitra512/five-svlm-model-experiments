
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"

print("Mulai mengunduh processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Mulai mengunduh model...")

model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MODEL_ID,
    dtype="auto"
)

print("\nDownload berhasil!")
print("Model:", MODEL_ID)
