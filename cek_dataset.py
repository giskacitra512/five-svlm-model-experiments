import duckdb
from pathlib import Path

# Lokasi dataset
folder = Path("dataset/vqarad")

train_file = next(folder.glob("train-*.parquet"))
test_file = next(folder.glob("test-*.parquet"))

# Membuka dataset
con = duckdb.connect()

for nama, file in [("TRAIN", train_file), ("TEST", test_file)]:

    print(f"\n===== DATASET {nama} =====")

    path = file.resolve().as_posix()

    # Menghitung jumlah data
    jumlah = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{path}')"
    ).fetchone()[0]

    print("Jumlah data:", jumlah)

    # Melihat nama kolom dan tipe datanya
    kolom = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{path}')"
    ).fetchall()

    print("\nStruktur kolom:")
    for item in kolom:
        print(item[0], ":", item[1])

    # Melihat satu contoh data
    contoh = con.execute(
        f"SELECT * FROM read_parquet('{path}') LIMIT 1"
    ).fetchone()

    print("\nContoh data:")
    for nama_kolom, nilai in zip([x[0] for x in kolom], contoh):
        if isinstance(nilai, bytes):
            print(nama_kolom, ":", f"[Data biner, {len(nilai)} bytes]")
        else:
            print(nama_kolom, ":", str(nilai)[:300])

con.close()
import duckdb
from pathlib import Path
from PIL import Image
import io

# Ambil satu data dari test
file = next(Path("dataset/vqarad").glob("test-*.parquet"))

data = duckdb.execute(
    f"""
    SELECT image.bytes, question, answer
    FROM read_parquet('{file.resolve().as_posix()}')
    LIMIT 1
    """
).fetchone()

# Simpan gambar
gambar_bytes, question, answer = data

gambar = Image.open(io.BytesIO(gambar_bytes))
gambar.save("sample_vqarad.jpg")

print("\n===== SAMPLE VQA-RAD =====")
print("Question:", question)
print("Answer:", answer)
print("Image size:", gambar.size)
print("Image format:", gambar.format)
print("Gambar berhasil disimpan!")