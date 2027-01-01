"""Check the standard SDXL, refiner and reduced-memory callbacks offline."""
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from diffusers import DiffusionPipeline
import torch


for example in sorted(Path("src/diffusion-pipeline").glob("*.py")):
    pipeline = Mock(return_value=SimpleNamespace(images=["frame"]))
    pipeline.to.return_value = pipeline
    cpu = torch.Generator()
    with patch.object(DiffusionPipeline, "from_pretrained", return_value=pipeline), \
         patch.object(torch, "Generator", return_value=cpu):
        demo = runpy.run_path(str(example))
        assert demo["demo"].get_config_file()["components"]
        inputs = ("test", "", 512, 512, 7.5, 25, 11)
        if example.stem == "basic":
            assert demo["imagine"](*inputs) == "frame"
        else:
            assert demo["imagine"](*inputs, True) == ["frame"] * 3
        assert pipeline.call_args_list[0].kwargs["generator"].initial_seed() == 11
