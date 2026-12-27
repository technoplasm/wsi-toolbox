"""Real Transformers loading of local checkpoints under dotted Hub cache paths."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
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


@pytest.mark.parametrize("number, preset", list(enumerate(FEATHER_PRESETS, start=1)))
def test_real_loader_resolves_relative_imports_for_all_dotted_repositories(tmp_path, number, preset):
    spec = FEATHER_PRESETS[preset]
    revision = f"{number:040x}"
    snapshot = tmp_path / ("models--" + spec.hub_id.replace("/", "--")) / "snapshots" / revision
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
            # Ones and zeros: the expected output is exact on every CPU. bfloat16, so that loading also has to
            # give float32 parameters for the float32 features (from_pretrained keeps the checkpoint's dtype).
            "pool.projection.weight": torch.eye(512, spec.feature_dim, dtype=torch.bfloat16),
            # Reproduce the official checkpoint retaining a head
            # while inference explicitly requests num_classes=0.
            "model.classifier.weight": torch.zeros(108, 512, dtype=torch.bfloat16),
            "model.classifier.bias": torch.zeros(108, dtype=torch.bfloat16),
        },
        str(snapshot / "model.safetensors"),
        metadata={"format": "pt"},
    )
    # A fresh process also exercises real relative imports (and the transformers shims), without
    # reusing classes/module registrations from another variant or leaking them into this one.
    code = textwrap.dedent(f"""\
        import torch
        from unittest.mock import patch
        from wsi_toolbox.presets.slide import create_slide_preset_model
        with patch('wsi_toolbox.presets.slide.feather.snapshot_download', return_value={str(snapshot)!r}):
            model = create_slide_preset_model({preset!r}).eval()
        assert {{p.dtype for p in model.parameters()}} == {{torch.float32}}
        result = model.encode_slide_from_patch_features(torch.full((1, 4, {spec.feature_dim}), 2.0))
        torch.testing.assert_close(result, torch.full((1, 512), 2.0))
        print('checkpoint and relative imports loaded')
    """)
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_MODULES_CACHE=str(tmp_path / "modules"))
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "checkpoint and relative imports loaded" in completed.stdout
