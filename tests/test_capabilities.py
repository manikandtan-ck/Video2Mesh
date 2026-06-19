from mac_3d_recon_poc.utils.capabilities import collect_capabilities


def test_capabilities_report_model_boundaries() -> None:
    capabilities = collect_capabilities()

    assert capabilities["models"]["placeholder_reconstruction"]["available"] is True
    assert capabilities["models"]["nvidia_dvlt_dejaview"]["available"] is False
    assert capabilities["models"]["meta_meshflow"]["available"] is False
    assert "python" in capabilities
