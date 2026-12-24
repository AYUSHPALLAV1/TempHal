import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import classifier_setup as setup


class ArtifactChecks(TestCase):
    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(setup.classifier_ready(root))
            for name in ("config.json", "tokenizer.json", "model.safetensors"):
                (root / name).write_text("fixture")
            self.assertTrue(setup.classifier_ready(root))

    def test_no_token_or_network_needed_for_ui(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(setup, "classifier_ready", return_value=False):
            self.assertFalse(setup.prepare_classifier())
