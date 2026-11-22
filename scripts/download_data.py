import hashlib
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
SHA256 = "aab991a970e58210de853bb8078ce0e63abb4d9412fdc5c79792dae3d8e1721a"
CSV_IN_ZIP = "MetroPT3(AirCompressor).csv"
RAW_DATA_PATH = Path("data/raw")
ZIP_PATH = RAW_DATA_PATH / "metropt3.zip"
CSV_PATH = RAW_DATA_PATH / "metropt3.csv"


def sha256_checker(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    if CSV_PATH.exists():
        print(f"{CSV_PATH} already exists, skipping download.")
        if sha256_checker(ZIP_PATH) != SHA256:
            raise ValueError(f"Checksum mismatch for {ZIP_PATH}")
        else:
            print("Checksum for zip is valid.")
        return

    RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading {URL} -> {ZIP_PATH}\n this may take a while...")
        urlretrieve(URL, ZIP_PATH)

    checksum = sha256_checker(ZIP_PATH)
    if checksum != SHA256:
        ZIP_PATH.unlink()
        raise ValueError(f"Checksum mismatch: expected {SHA256}, got {checksum}")
    print("Downloaded file is valid.")

    with zipfile.ZipFile(ZIP_PATH) as zf:
        CSV_PATH.write_bytes(
            zf.read(CSV_IN_ZIP)
        )  # avoid extracting the whole zip file (skip pdf)
    print(f"Saved {CSV_PATH}")


if __name__ == "__main__":
    main()
