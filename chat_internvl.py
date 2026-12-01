
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "OpenGVLab/InternVL3_5-2B-HF"

print("Loading InternVL3.5...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    trust_remote_code=True,
    device_map="auto"
)

model.eval()

image_path = input("\nEnter image path: ").strip()
image_path = image_path.replace("\\", "/")

image = Image.open(image_path).convert("RGB")

print("\nInternVL3.5 is ready!")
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

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )

    new_tokens = outputs[:, inputs["input_ids"].shape[1]:]

    answer = processor.decode(
        new_tokens[0],
        skip_special_tokens=True
    )

    print("\nInternVL3.5:", answer.strip(), "\n")
