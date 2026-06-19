import pytest

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import ModelUnavailableError
from mac_3d_recon_poc.meshing.base import get_meshing_model
from mac_3d_recon_poc.reconstruction.base import get_reconstruction_model


def test_dvlt_stub_raises_clear_unavailable(tmp_path) -> None:
    model = get_reconstruction_model("dvlt")

    with pytest.raises(ModelUnavailableError, match="NVIDIA DVLT"):
        model.run([], tmp_path, AppConfig())


def test_meshflow_stub_raises_clear_unavailable(tmp_path) -> None:
    model = get_meshing_model("meshflow")

    with pytest.raises(ModelUnavailableError, match="Meta MeshFlow"):
        model.run(tmp_path / "pointcloud.ply", tmp_path, AppConfig())
