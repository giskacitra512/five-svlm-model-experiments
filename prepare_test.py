import duckdb
import csv
from pathlib import Path

# Lokasi dataset
folder = Path("dataset/vqarad")
test_file = next(folder.glob("test-*.parquet"))

# Folder untuk menyimpan gambar sampel
image_folder = Path("dataset/vqarad/sample_images")
image_folder.mkdir(parents=True, exist_ok=True)

# Ambil 20 data dari test set
query = f"""
SELECT image, question, answer
FROM read_parquet('{test_file.resolve().as_posix()}')
LIMIT 20
"""

data = duckdb.execute(query).fetchall()

# Siapkan file CSV
output = Path("dataset/vqarad/sample_20.csv")

with open(output, "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.writer(file)

    writer.writerow([
        "id",
        "image_path",
        "question_en",
        "question_id",
        "reference_answer"
    ])

    for i, (image, question, answer) in enumerate(data, start=1):

        # Simpan gambar
        image_path = image_folder / f"image_{i:02d}.jpg"
        image_path.write_bytes(image["bytes"])

        writer.writerow([
            i,
            str(image_path),
            question,
            "",
            answer
        ])

print("Berhasil menyiapkan sampel!")
print("Jumlah data:", len(data))
print("CSV:", output)
print("Gambar:", image_folder)
import csv
from pathlib import Path

translations = [
    "Apakah terdapat indikasi aneurisma aorta?",
    "Apakah terdapat konsolidasi ruang udara pada sisi kiri?",
    "Apakah terdapat kelainan intraparenkim pada lapang paru?",
    "Sisi manakah dari batas jantung yang tersamarkan?",
    "Di manakah letak ginjal pada citra ini?",
    "Apakah ginjal terlihat pada citra ini?",
    "Apakah kolon lebih menonjol pada sisi kanan atau kiri pasien?",
    "Pada bagian manakah kolon paling menonjol dari tampilan ini?",
    "Apakah ukuran jantung pada citra ini lebih kecil atau lebih besar dibandingkan jika citra diambil dengan proyeksi AP?",
    "Apakah hati terlihat pada citra ini?",
    "Apakah ini merupakan citra aksial?",
    "Struktur anatomi apa saja yang terlihat pada citra ini?",
    "Apakah struktur yang tampak radiolusens di antara area opak pada paru kanan ini?",
    "Apakah terdapat indikasi kelainan pada parenkim paru?",
    "Apakah terdapat fraktur pada tulang temporal?",
    "Apakah terdapat konsolidasi pada paru-paru?",
    "Apa jenis citra ini?",
    "Apakah struktur yang tampak opak di anterior ginjal kanan ini?",
    "Apakah girus otak mengalami atrofi?",
    "Apakah terdapat perubahan pada anatomi girus otak?"
]

csv_path = Path("dataset/vqarad/sample_20.csv")

with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
    columns = list(rows[0].keys())

for row, translation in zip(rows, translations):
    row["question_id"] = translation

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

print("20 pertanyaan berhasil diterjemahkan!")