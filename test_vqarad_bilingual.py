
import csv
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
CSV_PATH = "dataset/vqarad/sample_20.csv"

# 1. Memuat data sampel pertama
with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    sample = next(reader)

image_path = sample["image_path"].replace("\\", "/")

image = Image.open(image_path).convert("RGB")
question_en = sample["question_en"]
question_id = sample["question_id"]
reference = sample["reference_answer"]

# 2. Memuat model dan processor
print("Memuat SmolVLM...")
processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16
).to("cuda")

model.eval()

# 3. Fungsi untuk menguji satu pertanyaan
def ask_model(question):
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

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    # Mengambil token jawaban saja, bukan prompt
    new_tokens = output[:, inputs["input_ids"].shape[1]:]

    answer = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True
    )[0]

    return answer.strip()


# 4. Pengujian bahasa Inggris
print("\n=== PERTANYAAN BAHASA INGGRIS ===")
print(question_en)

answer_en = ask_model(question_en)
print("Jawaban model:", answer_en)

# 5. Pengujian bahasa Indonesia
print("\n=== PERTANYAAN BAHASA INDONESIA ===")
print(question_id)

answer_id = ask_model(question_id)
print("Jawaban model:", answer_id)

# 6. Reference answer
print("\n=== REFERENCE ANSWER DATASET ===")
print(reference)

print("\n=== PENGUJIAN SELESAI ===")
print("GPU:", torch.cuda.get_device_name(0))
