# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`train --checkpoint` followed by `train --resume` continues the run."""
import json

import pytest

from amv_train.runtime.runner import run_session


@pytest.mark.parametrize("model", ["lora", "mlp"])
def test_resume_from_the_checkpoint_of_a_previous_session(tmp_path, capsys, model):
    ckpt = str(tmp_path / "c.safetensors")
    cfg = {"modelType": model, "dim": 8, "loraRank": 2, "epochs": 1, "batchSize": 4}
    run_session(dict(cfg, checkpointPath=ckpt))
    capsys.readouterr()
    run_session(dict(cfg, resumePath=ckpt))
    lines = capsys.readouterr().out.splitlines()
    assert lines[-1] == "__DONE__"
    assert json.loads(lines[0].split(":", 1)[1])["event"] == "step"
