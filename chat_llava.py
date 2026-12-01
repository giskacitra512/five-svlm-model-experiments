
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"

print("Loading LLaVA-OneVision...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    device_map="auto"
)

model.eval()

image_path = input("\nEnter image path: ").strip()
image_path = image_path.replace("\\", "/")

image = Image.open(image_path).convert("RGB")

print("\nLLaVA-OneVision is ready!")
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
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    inputs = inputs.to(model.device)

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

    print("\nLLaVA:", answer.strip(), "\n")
