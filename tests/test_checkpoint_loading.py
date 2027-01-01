import pickle

import pytest
import torch
from batchgenerators.utilities.file_and_folder_operations import save_json

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession


class _RunsCodeOnLoad:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return open, (self.marker, "w")


def test_loading_a_checkpoint_does_not_run_code_from_it(tmp_path):
    marker = tmp_path / "code_ran"
    (tmp_path / "fold_0").mkdir()
    save_json({}, str(tmp_path / "dataset.json"))
    save_json({}, str(tmp_path / "plans.json"))
    save_json({}, str(tmp_path / "inference_info.json"))
    torch.save({"payload": _RunsCodeOnLoad(str(marker))}, tmp_path / "fold_0" / "checkpoint_final.pth")
    session = nnInteractiveInferenceSession(device=torch.device("cpu"))

    with pytest.raises(Exception) as error:
        session.initialize_from_trained_model_folder(str(tmp_path))
    assert not marker.exists()
    assert isinstance(error.value, pickle.UnpicklingError)
