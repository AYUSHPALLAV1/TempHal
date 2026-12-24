"""Download only the classifier files used at inference time, on explicit opt-in."""
import os
from pathlib import Path


def classifier_ready(folder=Path("outputs/classifier")):
    if (folder / "config.json").is_file() and (folder / "model.safetensors").is_file() and (
        (folder / "tokenizer.json").is_file() or (folder / "vocab.txt").is_file()
    ):
        return True
    return False


def prepare_classifier():
    folder = Path("outputs/classifier")
    if classifier_ready(folder):
        return True
    if not os.getenv("TEMPHAL_CLASSIFIER_REPO"):
        return False
    if folder.exists() and any(folder.iterdir()):
        return False
    from huggingface_hub import snapshot_download
    try:
        snapshot = snapshot_download(
            repo_id=os.environ["TEMPHAL_CLASSIFIER_REPO"],
            revision=os.getenv("TEMPHAL_CLASSIFIER_REVISION") or "main",
            token=os.getenv("HF_TOKEN") or False,
            allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                            "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"],
        )
        source = Path(snapshot)
        if not classifier_ready(source):
            return False
        import json
        labels = json.loads((source / "config.json").read_text(encoding="utf8")).get("id2label", {})
        if set(labels.values()) != {"stable", "volatile", "uncertain"}:
            return False
        from shutil import copyfile
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "vocab.txt", "tokenizer_config.json",
                     "special_tokens_map.json", "model.safetensors"):
            if (source / name).is_file():
                copyfile(source / name, folder / name)
        return classifier_ready(folder)
    except Exception as error:
        print("Classifier setup failed:", type(error).__name__)
        return False
