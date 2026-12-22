from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODELS_DIR = Path(__file__).resolve().parent / "models"


def download_model() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / FILENAME

    if target_path.exists() and target_path.stat().st_size > 0:
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"Model already exists locally: {target_path} ({size_mb:.1f} MB)")
        return target_path

    print(f"Downloading {FILENAME} from {REPO_ID} (~1.12 GB)...")
    downloaded_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=str(MODELS_DIR),
    )

    final_path = Path(downloaded_path)
    size_mb = final_path.stat().st_size / (1024 * 1024)
    print(f"Download complete: {final_path} ({size_mb:.1f} MB)")
    return final_path


if __name__ == "__main__":
    download_model()