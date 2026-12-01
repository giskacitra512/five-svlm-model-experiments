
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

print("Memuat processor...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Memuat model ke GPU...")
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16
).to("cuda")

model.eval()

# Ganti dengan lokasi gambar sampel VQA-RAD
image = Image.open(
    "dataset/vqarad/sample_images/image_01.jpg"
).convert("RGB")

question = "What abnormalities are visible in this medical image?"

messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]
    }
]

prompt = processor.apply_chat_template(
    messages,
    add_generation_prompt=True
)

inputs = processor(
    text=prompt,
    images=[image],
    return_tensors="pt"
).to("cuda")

print("Mulai inferensi...")
with torch.no_grad():
    generated_ids = model.generate(
        **inputs,
        max_new_tokens=100
    )

answer = processor.batch_decode(
    generated_ids,
    skip_special_tokens=True
)

print("\nHASIL MODEL:")
print(answer[0])

print("\nGPU:", torch.cuda.get_device_name(0))
print("VRAM terpakai:", round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
