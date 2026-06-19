import sys


def test_default_path_has_no_torch() -> None:
    import mac_3d_recon_poc.config  # noqa: F401
    import mac_3d_recon_poc.pipeline.runner  # noqa: F401

    forbidden = {"torch", "dvlt", "meshflow"}
    assert forbidden.isdisjoint(sys.modules)


def test_research_adapters_do_not_import_torch() -> None:
    import mac_3d_recon_poc.meshing.meshflow_adapter  # noqa: F401
    import mac_3d_recon_poc.reconstruction.dvlt_adapter  # noqa: F401

    assert "torch" not in sys.modules
