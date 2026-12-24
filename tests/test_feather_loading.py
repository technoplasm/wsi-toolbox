"""Real Transformers loading of local checkpoints under dotted Hub cache paths."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from wsi_toolbox.presets.slide.feather import FEATHER_PRESETS

MODEL_CODE = """\
from .pooling import Pool
from .constants import SCALE
from transformers import PretrainedConfig, PreTrainedModel

class FixtureConfig(PretrainedConfig):
    model_type = "feather_loading_fixture"

    def __init__(self, in_dim=768, embed_dim=512, num_classes=0, **kwargs):
        super().__init__(**kwargs)
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.num_classes = num_classes

class FixtureModel(PreTrainedModel):
    config_class = FixtureConfig

    def __init__(self, config):
        super().__init__(config)
        self.pool = Pool(config.in_dim, config.embed_dim)
        self.post_init()

    def forward_features(self, features, return_attention=False):
        return self.pool(features) * SCALE, {}
"""

POOL_CODE = """\
from torch import nn

class Pool(nn.Module):
    def __init__(self, in_dim, embed_dim):
        super().__init__()
        self.projection = nn.Linear(in_dim, embed_dim, bias=False)

    def forward(self, features):
        return self.projection(features.mean(dim=1))
"""


class FeatherLoadingTests(unittest.TestCase):
    def test_real_loader_resolves_relative_imports_for_all_dotted_repositories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for number, (preset, spec) in enumerate(FEATHER_PRESETS.items(), start=1):
                with self.subTest(preset=preset):
                    revision = f"{number:040x}"
                    snapshot = root / ("models--" + spec.hub_id.replace("/", "--")) / "snapshots" / revision
                    snapshot.mkdir(parents=True)
                    (snapshot / "config.json").write_text(
                        json.dumps(
                            {
                                "model_type": "feather_loading_fixture",
                                "in_dim": spec.feature_dim,
                                "embed_dim": 512,
                                "num_classes": 0,
                                "auto_map": {
                                    "AutoConfig": "modeling_fixture.FixtureConfig",
                                    "AutoModel": "modeling_fixture.FixtureModel",
                                },
                            }
                        )
                    )
                    (snapshot / "modeling_fixture.py").write_text(MODEL_CODE)
                    (snapshot / "pooling.py").write_text(POOL_CODE)
                    (snapshot / "constants.py").write_text("SCALE = 1.0\n")
                    save_file(
                        {
                            # Ones and zeros: the expected output is exact on every CPU
                            "pool.projection.weight": torch.eye(512, spec.feature_dim),
                            # Reproduce the official checkpoint retaining a head
                            # while inference explicitly requests num_classes=0.
                            "model.classifier.weight": torch.zeros(108, 512),
                            "model.classifier.bias": torch.zeros(108),
                        },
                        str(snapshot / "model.safetensors"),
                        metadata={"format": "pt"},
                    )
                    # A fresh process also exercises real relative imports, without
                    # reusing classes/module registrations from another variant.
                    code = textwrap.dedent(f"""\
                        import torch
                        from unittest.mock import patch
                        from wsi_toolbox.presets.slide import create_slide_preset_model
                        with patch('wsi_toolbox.presets.slide.feather.snapshot_download', return_value={str(snapshot)!r}):
                            model = create_slide_preset_model({preset!r}).eval()
                        result = model.encode_slide_from_patch_features(torch.full((1, 4, {spec.feature_dim}), 2.0))
                        torch.testing.assert_close(result, torch.full((1, 512), 2.0))
                        print('checkpoint and relative imports loaded')
                    """)
                    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_MODULES_CACHE=str(root / "modules"))
                    completed = subprocess.run(
                        [sys.executable, "-c", code],
                        cwd=Path(__file__).resolve().parents[1],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    self.assertIn("checkpoint and relative imports loaded", completed.stdout)


if __name__ == "__main__":
    unittest.main()
