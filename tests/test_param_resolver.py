"""Unit tests for the deterministic ParamResolver."""

import pytest

from backend.src.orchestrator.param_resolver import MissingParam, ParamResolver
from backend.src.registry.schema import (
    InputType,
    PipelineHints,
    RuntimeConfig,
    StepConfig,
    ToolCategory,
    ToolInput,
    ToolManifest,
    ToolOutput,
)


# ── Helpers to build manifests quickly ────────────────────────────────────


def _input(name, typ="directory", required=True, default=None):
    return ToolInput(name=name, type=InputType(typ), required=required, default=default)


def _output(name, typ="directory", fmt=""):
    return ToolOutput(name=name, type=InputType(typ), format=fmt)


def _tool(name, inputs=None, outputs=None, depends_on=None, category="utility"):
    return ToolManifest(
        name=name,
        display_name=name,
        summary=f"Test tool {name}",
        category=ToolCategory(category),
        inputs=inputs or [],
        outputs=outputs or [],
        depends_on=depends_on or [],
        steps=[StepConfig(name="run", command=f"python {name}.py")],
        runtime=RuntimeConfig(),
    )


WORKSPACE = "/workspace/abc123/output"


# ── Registry fixture matching real tools ──────────────────────────────────


@pytest.fixture
def registry():
    """Minimal registry matching the key wiring patterns in the real project."""
    return {
        "patch_extraction": _tool(
            "patch_extraction",
            inputs=[
                _input("input_dir", "directory", required=True),
                _input("output_dir", "directory", required=False, default="./Output/Patches"),
                _input("patch_size", "integer", required=False, default="2048"),
                _input("stride", "integer", required=False, default="2048"),
            ],
            outputs=[_output("patches_dir", "directory")],
            category="preprocessing",
        ),
        "collagen": _tool(
            "collagen",
            inputs=[
                _input("patients_folder_path", "directory", required=True),
                _input("save_path", "directory", required=True),
            ],
            outputs=[_output("features_csv", "file", "csv")],
            depends_on=["patch_extraction"],
            category="handcrafted",
        ),
        "hovernet": _tool(
            "hovernet",
            inputs=[
                _input("patients_folder_path", "directory", required=True),
                _input("rois", "string", required=False, default="tumor periphery tissue"),
                _input("gpu", "integer", required=False, default="0"),
            ],
            outputs=[_output("results_dir", "directory")],
            depends_on=["patch_extraction"],
            category="handcrafted",
        ),
        "tumor_detection": _tool(
            "tumor_detection",
            inputs=[
                _input("input_dir", "file", required=True),
                _input("output_dir", "directory", required=False, default="./masks"),
                _input("threshold", "float", required=False, default="1.0"),
            ],
            outputs=[_output("masks_dir", "directory", "png")],
            depends_on=["patch_extraction"],
            category="handcrafted",
        ),
        "trident": _tool(
            "trident",
            inputs=[
                _input("wsi_dir", "directory", required=True),
                _input("job_dir", "directory", required=False, default="./Output/trident_processed"),
                _input("patch_encoder", "string", required=False, default="conch_v15"),
            ],
            outputs=[_output("features_dir", "directory", "h5")],
        ),
        "mil": _tool(
            "mil",
            inputs=[
                _input("clinical_csv", "file", required=True),
                _input("feats_path", "directory", required=True),
                _input("slides_path", "directory", required=True),
                _input("output_csv", "file", required=True),
                _input("job_dir", "directory", required=True),
                _input("fm_feature_dim", "integer", required=True, default="512"),
            ],
            outputs=[_output("aggregated_csv", "file", "csv")],
            depends_on=["trident"],
            category="aggregation",
        ),
        "combine_features": _tool(
            "combine_features",
            inputs=[
                _input("feature_dirs", "directory", required=True),
                _input("clinical_csv", "file", required=False),
                _input("output_csv", "file", required=True),
            ],
            outputs=[_output("combined_csv", "file", "csv")],
        ),
        "survival_analysis": _tool(
            "survival_analysis",
            inputs=[
                _input("train_csv", "file", required=True),
                _input("holdout_csv", "file", required=True),
                _input("output_dir", "directory", required=True),
            ],
            outputs=[_output("results_dir", "directory")],
            depends_on=["combine_features"],
            category="survival",
        ),
        "miphei_vit": _tool(
            "miphei_vit",
            inputs=[
                _input("slide_path", "file", required=True),
                _input("output_dir", "directory", required=False),
            ],
            outputs=[_output("ome_tiff", "file", "ome.tiff")],
            category="foundation",
        ),
        "path2space": _tool(
            "path2space",
            inputs=[
                _input("patients_folder_path", "directory", required=True),
                _input("output_dir", "directory", required=True),
                _input("models_dir", "directory", required=True, default="${TOOL_DIR}/models/regression"),
            ],
            outputs=[_output("predictions_csv", "file", "csv")],
            category="spatial",
        ),
    }


# ── Test: regex extraction ────────────────────────────────────────────────


class TestQueryExtraction:
    def test_absolute_path_assigned_to_root_tool(self, registry):
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["patch_extraction"],
            "extract patches from /data/cohort1/slides",
            WORKSPACE,
        )
        assert params["patch_extraction"]["input_dir"] == "/data/cohort1/slides"

    def test_home_path_extracted(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["trident"],
            "run trident on ~/wsi_data/tcga",
            WORKSPACE,
        )
        assert params["trident"]["wsi_dir"] == "~/wsi_data/tcga"

    def test_path_goes_to_root_not_downstream(self, registry):
        """User path goes to patch_extraction (root), not collagen (downstream)."""
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "collagen"],
            "run collagen on patches at /data/slides",
            WORKSPACE,
        )
        assert params["patch_extraction"]["input_dir"] == "/data/slides"
        # collagen gets its input via wiring, not from user query
        assert params["collagen"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"

    def test_threshold_extracted(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["tumor_detection"],
            "detect tumors with threshold 0.7",
            WORKSPACE,
        )
        assert params["tumor_detection"]["threshold"] == "0.7"

    def test_no_path_in_query(self, registry):
        """When no path is provided, root tool input is missing."""
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["patch_extraction"],
            "extract patches from my slides",
            WORKSPACE,
        )
        assert "input_dir" not in params["patch_extraction"]
        assert any(m.param_name == "input_dir" for m in missing)

    def test_file_path_for_file_input(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["miphei_vit"],
            "predict staining for /slides/patient_01.svs",
            WORKSPACE,
        )
        assert params["miphei_vit"]["slide_path"] == "/slides/patient_01.svs"


# ── Test: upstream wiring ─────────────────────────────────────────────────


class TestUpstreamWiring:
    def test_collagen_wired_to_patch_extraction(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "collagen"],
            "run pipeline on /data/slides",
            WORKSPACE,
        )
        assert params["collagen"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"

    def test_hovernet_wired_to_patch_extraction(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "hovernet"],
            "run pipeline on /data/slides",
            WORKSPACE,
        )
        assert params["hovernet"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"

    def test_tumor_detection_wired_to_patch_extraction(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "tumor_detection"],
            "run pipeline on /data/slides",
            WORKSPACE,
        )
        assert params["tumor_detection"]["input_dir"] == f"{WORKSPACE}/output/patch_extraction"

    def test_mil_wired_to_trident(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["trident", "mil"],
            "run MIL on /data/wsi with clinical /data/clinical.csv",
            WORKSPACE,
        )
        assert params["mil"]["feats_path"] == f"{WORKSPACE}/output/trident"

    def test_no_wiring_for_independent_tools(self, registry):
        """trident has no depends_on, so no wiring even if patch_extraction is in plan."""
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "trident"],
            "run pipeline on /data/slides",
            WORKSPACE,
        )
        # trident gets path from user query (it's a root tool)
        assert params["trident"]["wsi_dir"] == "/data/slides"


# ── Test: output directories ──────────────────────────────────────────────


class TestOutputDirs:
    def test_output_dir_auto_generated(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction"],
            "extract patches from /data/slides",
            WORKSPACE,
        )
        assert params["patch_extraction"]["output_dir"] == f"{WORKSPACE}/output/patch_extraction"

    def test_save_path_auto_generated(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction", "collagen"],
            "run collagen on /data/slides",
            WORKSPACE,
        )
        assert params["collagen"]["save_path"] == f"{WORKSPACE}/output/collagen"

    def test_job_dir_auto_generated(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["trident"],
            "run trident on /data/wsi",
            WORKSPACE,
        )
        assert params["trident"]["job_dir"] == f"{WORKSPACE}/output/trident"


# ── Test: defaults from SKILL.md ─────────────────────────────────────────


class TestDefaults:
    def test_numeric_defaults_applied(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["patch_extraction"],
            "extract patches from /data/slides",
            WORKSPACE,
        )
        assert params["patch_extraction"]["patch_size"] == "2048"
        assert params["patch_extraction"]["stride"] == "2048"

    def test_string_defaults_applied(self, registry):
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["hovernet"],
            "run hovernet on /data/patches",
            WORKSPACE,
        )
        assert params["hovernet"]["rois"] == "tumor periphery tissue"
        assert params["hovernet"]["gpu"] == "0"

    def test_tool_dir_defaults_skipped(self, registry):
        """Defaults starting with ${TOOL_DIR} are resolved at render time, not here."""
        resolver = ParamResolver(registry)
        params, _ = resolver.resolve(
            ["path2space"],
            "predict gene expression from /data/patches",
            WORKSPACE,
        )
        # models_dir has default ${TOOL_DIR}/models/regression — should NOT be in resolved params
        assert "models_dir" not in params["path2space"]


# ── Test: missing params ─────────────────────────────────────────────────


class TestMissing:
    def test_missing_required_flagged(self, registry):
        resolver = ParamResolver(registry)
        _, missing = resolver.resolve(
            ["patch_extraction"],
            "extract patches please",
            WORKSPACE,
        )
        assert len(missing) == 1
        assert missing[0].param_name == "input_dir"
        assert missing[0].tool_name == "patch_extraction"

    def test_no_missing_when_all_resolved(self, registry):
        resolver = ParamResolver(registry)
        _, missing = resolver.resolve(
            ["patch_extraction", "collagen"],
            "run pipeline on /data/slides",
            WORKSPACE,
        )
        assert len(missing) == 0

    def test_tool_dir_default_not_flagged_as_missing(self, registry):
        """Params with ${TOOL_DIR} defaults are not missing — render_args handles them."""
        resolver = ParamResolver(registry)
        _, missing = resolver.resolve(
            ["path2space"],
            "predict from /data/patches",
            WORKSPACE,
        )
        assert not any(m.param_name == "models_dir" for m in missing)


# ── Test: full pipeline flows ─────────────────────────────────────────────


class TestFullPipeline:
    def test_patch_to_collagen_pipeline(self, registry):
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["patch_extraction", "collagen"],
            "run collagen analysis on /data/cohort1/slides",
            WORKSPACE,
        )
        assert len(missing) == 0
        # patch_extraction gets user path
        assert params["patch_extraction"]["input_dir"] == "/data/cohort1/slides"
        assert params["patch_extraction"]["output_dir"] == f"{WORKSPACE}/output/patch_extraction"
        # collagen wired from patch_extraction
        assert params["collagen"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"
        assert params["collagen"]["save_path"] == f"{WORKSPACE}/output/collagen"

    def test_multi_tool_pipeline(self, registry):
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["patch_extraction", "collagen", "hovernet", "tumor_detection"],
            "run full analysis on /data/slides",
            WORKSPACE,
        )
        # All downstream tools wired to patch_extraction
        assert params["collagen"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"
        assert params["hovernet"]["patients_folder_path"] == f"{WORKSPACE}/output/patch_extraction"
        assert params["tumor_detection"]["input_dir"] == f"{WORKSPACE}/output/patch_extraction"

    def test_trident_to_mil_pipeline(self, registry):
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["trident", "mil"],
            "aggregate features from /data/wsi",
            WORKSPACE,
        )
        assert params["trident"]["wsi_dir"] == "/data/wsi"
        assert params["mil"]["feats_path"] == f"{WORKSPACE}/output/trident"

    def test_independent_tool(self, registry):
        """miphei_vit has no dependencies — gets path from query directly."""
        resolver = ParamResolver(registry)
        params, missing = resolver.resolve(
            ["miphei_vit"],
            "predict virtual IF for /slides/test.svs",
            WORKSPACE,
        )
        assert params["miphei_vit"]["slide_path"] == "/slides/test.svs"
        assert params["miphei_vit"]["output_dir"] == f"{WORKSPACE}/output/miphei_vit"
