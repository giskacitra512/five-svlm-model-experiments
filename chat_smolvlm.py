
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

# ==========================================
# 1. LOAD MODEL
# ==========================================

print("Loading SmolVLM...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16
).to("cuda")

model.eval()

print("Model loaded successfully!")

# ==========================================
# 2. LOAD MEDICAL IMAGE
# ==========================================

image_path = input("\nEnter image path: ").strip()
image_path = image_path.replace("\\", "/")

try:
    image = Image.open(image_path).convert("RGB")
    print("Image loaded successfully!")
except Exception as e:
    print("Failed to load image:", e)
    exit()

# ==========================================
# 3. CONVERSATION HISTORY
# ==========================================

messages = []
image_sent = False

print("\nSmolVLM is ready!")
print("Ask your questions in English or Indonesian.")
print("Type 'reset' to clear conversation history.")
print("Type 'exit' to stop.\n")

# ==========================================
# 4. CHAT LOOP
# ==========================================

while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Chat ended.")
        break

    if question.lower() == "reset":
        messages = []
        image_sent = False
        print("\nConversation history cleared.\n")
        continue

    if not question:
        continue

    # Gambar hanya dimasukkan pada pertanyaan pertama
    if not image_sent:

        content = [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]

        image_sent = True

    else:

        content = [
            {"type": "text", "text": question}
        ]

    messages.append({
        "role": "user",
        "content": content
    })

    # Membuat prompt berdasarkan riwayat percakapan
    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    # Gambar hanya diproses pada pertanyaan pertama
    inputs = processor(
        text=prompt,
        images=[image] if len(messages) > 0 and any(
            item["type"] == "image"
            for item in messages[0]["content"]
        ) else None,
        return_tensors="pt"
    ).to("cuda")

    # ======================================
    # 5. MODEL INFERENCE
    # ======================================

    try:

        with torch.no_grad():

            output = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False
            )

        new_tokens = output[
            :, inputs["input_ids"].shape[1]:
        ]

        answer = processor.batch_decode(
            new_tokens,
            skip_special_tokens=True
        )[0].strip()

        # Simpan jawaban model ke riwayat
        messages.append({
            "role": "assistant",
            "content": [
                {"type": "text", "text": answer}
            ]
        })

        print("\nSmolVLM:", answer, "\n")

    except torch.cuda.OutOfMemoryError:

        print("\nERROR: GPU memory is insufficient.")
        print("Try resetting the conversation or restarting the program.\n")

        messages.pop()

        torch.cuda.empty_cache()

    except Exception as e:

        print("\nERROR:", e, "\n")
        messages.pop()
