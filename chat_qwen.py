
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

print("Loading Qwen2.5-VL...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForMultimodalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto"
)

model.eval()

image_path = input("\nEnter image path: ").strip()
image_path = image_path.replace("\\", "/")

image = Image.open(image_path).convert("RGB")

print("\nQwen2.5-VL is ready!")
print("Ask your questions.")
print("Type 'exit' to stop.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Chat ended.")
        break

    if not question:
        continue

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
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[prompt],
        images=[image],
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )

    new_tokens = output[:, inputs["input_ids"].shape[1]:]

    answer = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True
    )[0]

    print("\nQwen2.5-VL:", answer.strip(), "\n")
