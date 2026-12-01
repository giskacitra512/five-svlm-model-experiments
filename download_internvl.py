
from huggingface_hub import snapshot_download

MODEL_ID = "OpenGVLab/InternVL3_5-2B-HF"

print("Mulai mengunduh InternVL3.5-2B...")

snapshot_download(
    repo_id=MODEL_ID
)

print("\nDownload berhasil!")
print("Model:", MODEL_ID)
