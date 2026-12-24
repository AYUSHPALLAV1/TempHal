"""Validate the Space file list locally. Only --publish creates a remote commit."""
import os
import sys
from pathlib import Path

SPACE = "ayushpallav1/TempHal"
FILES = (
    "README.md", "app.py", "config.yaml", "requirements.txt", "classifier_setup.py",
    "classifier_inference.py", "nlp_utils.py", "modules/__init__.py", "modules/db.py",
    "modules/gemini_client.py", "modules/paraphraser.py", "modules/prober.py",
    "modules/retriever.py",
)


def main():
    for name in FILES:
        path = Path(name)
        if not path.is_file() or path.resolve() != Path.cwd() / path:
            raise SystemExit("Missing or redirected file: " + name)
        if name.endswith(".py"):
            compile(path.read_bytes(), name, "exec")
    print("Validated", len(FILES), "runtime files")
    if sys.argv[1:] != ["--publish"]:
        return
    if not os.getenv("HF_SPACE_WRITE"):
        raise SystemExit("Configure the space-deploy environment secret HF_SPACE_WRITE.")
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi(token=os.environ["HF_SPACE_WRITE"])
    target = api.space_info(SPACE)
    if not target.sha:
        raise SystemExit("No existing Space revision found")
    api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=target.sha,
                      operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=name)
                                  for name in FILES],
                      commit_message="Publish reviewed TempHal runtime " + os.getenv("GITHUB_SHA", "")[:12])
    print("Space update submitted. Verify the remote build and setup screen.")


if __name__ == "__main__":
    main()
