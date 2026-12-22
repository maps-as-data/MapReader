
def test_import():
    # This is based on all the imports found in the various tutorial notebooks
    from mapreader import (
        Annotator,
        ClassifierContainer,
        load_patches,
        AnnotationsLoader,
        loader,
        MapImages,
        PatchDataset,
        PatchContextDataset,
        Downloader,
        SheetDownloader,
        IIIFDownloader,
    )


def _modules_after(code):
    import json
    import subprocess
    import sys

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            f"{code}\nimport json, sys\nprint(json.dumps(list(sys.modules)))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(json.loads(out.splitlines()[-1]))


def test_import_is_lazy():
    # ``import mapreader`` should not load any of the heavy dependencies
    modules = _modules_after("import mapreader")
    for heavy in ["torch", "torchvision", "pandas", "geopandas", "matplotlib"]:
        assert heavy not in modules


def test_download_and_load_without_torch():
    # downloading, loading and annotating maps should not need torch
    modules = _modules_after(
        "from mapreader import SheetDownloader, MapImages, loader, Annotator"
    )
    assert "torch" not in modules
    assert "cartopy" not in modules
