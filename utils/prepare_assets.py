import kagglehub
import pandas as pd

from pathlib import Path
from PIL import Image

project_path = Path(__file__).resolve().parent.parent

path = kagglehub.dataset_download("grassknoted/asl-alphabet")

dataset_path = Path(path) / "asl_alphabet_train"

if (dataset_path / "asl_alphabet_train").is_dir():
    dataset_path = dataset_path / "asl_alphabet_train"

assets_path = project_path / "assets" / "asl_examples"
assets_path.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    project_path / "results" / "split_manifest.csv"
)

train_df = df[df["split"] == "train"]

for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":

    subset = train_df[train_df["label"] == letter]

    sample = subset.sample(1, random_state=42).iloc[0]

    image_path = dataset_path / sample["filepath"]

    with Image.open(image_path) as image:
        image.convert("RGB").save(
            assets_path / f"{letter}.jpg"
        )

    print(f"[OK] {letter}.jpg")

print("ASL learning assets berhasil dibuat!")