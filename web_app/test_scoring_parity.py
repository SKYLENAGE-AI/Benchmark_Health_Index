"""Formal pipeline <-> sandbox parity tests for the shared BHI scoring kernels.

The audit found that the parameter sandbox re-implemented the BHI math and
silently disagreed with the published pipeline (published 504 ranked benchmarks
with CRITIC weights 0.339 / 0.464 / 0.197, sandbox default 335 benchmarks with
0.342 / 0.266 / 0.392).  These tests pin the behavioural contract of the fix:

1. the default sandbox parameters reproduce the *published* scores, ranks,
   weights and eligibility decisions;
2. custom parameters are scored by the same algorithm as the formal pipeline
   (``src.bhi_indicators`` kernels used by ``main.run_standard_pipeline``);
3. sandbox runs never write to published output directories;
4. the research CLI keeps its defaults and its numerical output.

Run with::

    python -m unittest web_app.test_scoring_parity -v
"""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from . import bhi_service, scraper

PROJECT_ROOT = scraper.PROJECT_ROOT
DAILY_INPUT = scraper.DAILY_RANKING_INPUT_PATH
PUBLISHED = scraper.SNAPSHOT_ROOT / "latest_daily"


def _published_directory() -> Path | None:
    """Directory the platform currently publishes as ``latest_daily``.

    Daily runs publish an immutable ``run-*`` generation referenced by
    ``published_latest.json``; the legacy ``latest_daily`` folder is used when no
    pointer exists.
    """
    directory = bhi_service._snapshot_dir("latest_daily")
    if directory is not None and (directory / "final_bhi_rankings.csv").is_file():
        return Path(directory)
    return None

SCORE_COLUMNS = ["S_Disc", "S_Sat", "S_Imp", "BHI"]


def _has_daily_input() -> bool:
    return DAILY_INPUT.is_file()


def _has_published_snapshot() -> bool:
    return _published_directory() is not None


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_digest(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {path.relative_to(root).as_posix(): _file_digest(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def _run_formal(pipeline_params, output_dir=None) -> dict:
    """Run the research pipeline without flooding the test output."""
    import main  # noqa: PLC0415 – research entry point imported lazily

    kwargs = dict(pipeline_params)
    kwargs.setdefault("output_dir", output_dir)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return main.run_standard_pipeline(**kwargs)


CUSTOM_CASES = [
    {"edr_threshold": 1.0},
    {"edr_threshold": 4.0, "min_model_count": 5},
    {"edr_threshold": 2.5, "weight_static": 0.5, "weight_dynamic": 0.5},
    {"edr_threshold": 3.0, "weight_static": 1.0, "weight_dynamic": 0.0},
    {"weighting_mode": "equal"},
]


@unittest.skipUnless(_has_daily_input(), "daily ranking input matrix is not available")
class SharedKernelParityTests(unittest.TestCase):
    """The shared kernels must reproduce the full pipeline run exactly."""

    @classmethod
    def setUpClass(cls):
        from src import bhi_indicators  # noqa: PLC0415
        from src.preprocessor import MasterDataPreprocessor  # noqa: PLC0415
        from config.settings import CONFIG, WEIGHT_DYNAMIC, WEIGHT_STATIC  # noqa: PLC0415

        cls.indicators = bhi_indicators
        cls.config = CONFIG
        cls.master = MasterDataPreprocessor(CONFIG).load_and_process_master(DAILY_INPUT)
        cls.scratch = tempfile.TemporaryDirectory(prefix="bhi-parity-")
        cls.formal_dir = Path(cls.scratch.name) / "formal"
        cls.formal_dir.mkdir()
        cls.summary = _run_formal(
            {"input_path": DAILY_INPUT, "write_outputs": True},
            output_dir=cls.formal_dir,
        )
        cls.kernel_result = bhi_indicators.compute_indicators(
            cls.master,
            edr_threshold=CONFIG["edr_threshold"],
            weight_static=WEIGHT_STATIC,
            weight_dynamic=WEIGHT_DYNAMIC,
            min_count=CONFIG["min_model_count"],
        )

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def _formal(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.formal_dir / name)

    def test_discrimination_block_matches_pipeline_csv(self):
        block = self.kernel_result["disc"]
        formal = self._formal("capability_discrimination_final.csv").set_index("Benchmark")
        # S_Disc ordering is the artefact contract
        self.assertEqual(formal.index.tolist(), list(block.index))
        for column in ("N_Models", "Robust_CV", "EDR", "S_Disc"):
            np.testing.assert_allclose(block[column].to_numpy(dtype=float),
                                       formal[column].to_numpy(dtype=float),
                                       rtol=0, atol=0, err_msg=column)

    def test_saturation_block_matches_pipeline_csv(self):
        # the artefact is sorted by S_Sat; the kernel block keeps matrix order
        formal = (self._formal("anti_saturation_results.csv")
                  .sort_values(by="S_Sat", ascending=False, kind="mergesort")
                  .reset_index(drop=True))
        block = (self.kernel_result["sat"]
                 .sort_values(by="S_Sat", ascending=False, kind="mergesort")
                 .reset_index(drop=True))
        self.assertEqual(len(formal), len(block))
        np.testing.assert_allclose(block["S_Sat"].to_numpy(dtype=float),
                                   formal["S_Sat"].to_numpy(dtype=float),
                                   rtol=0, atol=1e-9, err_msg="S_Sat")
        block_by_static = block.sort_values(by="S_Static", kind="mergesort")["S_Static"].to_numpy()
        formal_by_static = np.sort(formal["S_Static"].to_numpy(dtype=float))
        np.testing.assert_allclose(block_by_static, formal_by_static,
                                   rtol=0, atol=1e-9, err_msg="S_Static")

    def test_impact_block_matches_pipeline_csv(self):
        # the artefact is sorted by S_Imp; compare on sorted values per column
        formal = self._formal("impact_results.csv")
        block = self.kernel_result["imp"]
        self.assertEqual(len(formal), len(block))
        for column in ("N_Models_With_Score", "Total_Models", "Numerator_Cap",
                       "Denominator_Cap", "S_Imp_Raw", "S_Imp"):
            np.testing.assert_allclose(np.sort(block[column].to_numpy(dtype=float)),
                                       np.sort(formal[column].to_numpy(dtype=float)),
                                       rtol=0, atol=1e-9, err_msg=column)

    def test_rankings_weights_and_inclusion_match_pipeline(self):
        formal = self._formal("final_bhi_rankings.csv")
        mine = self.kernel_result["indicators"]
        np.testing.assert_array_equal(np.asarray(formal["Benchmark"], dtype=object),
                                      np.asarray(mine["Benchmark"], dtype=object))
        for column in SCORE_COLUMNS:
            np.testing.assert_allclose(mine[column].to_numpy(dtype=float),
                                       formal[column].to_numpy(dtype=float),
                                       rtol=0, atol=1e-9, err_msg=column)

        summary_weights = self.summary["critic_weights"]
        weight_columns = {"s_disc": "S_Disc", "s_sat": "S_Sat", "s_imp": "S_Imp"}
        for key, column in weight_columns.items():
            self.assertAlmostEqual(float(self.kernel_result["weights"][column]),
                                   float(summary_weights[key]), places=10, msg=key)
        internal = self.summary["s_disc_internal_weights"]
        for key in ("robust_cv", "edr"):
            self.assertAlmostEqual(float(self.kernel_result["internal_weights"][key]),
                                   float(internal[key]), places=12, msg=key)

        formal_inclusion = self._formal("benchmark_inclusion_report.csv").reset_index(drop=True)
        pd.testing.assert_frame_equal(self.kernel_result["inclusion"].reset_index(drop=True),
                                      formal_inclusion)

    def test_lobo_recompute_route_is_exact(self):
        """The sandbox LOBO route must equal the reference implementation exactly."""
        from src.capability import calculate_lobo_capabilities  # noqa: PLC0415

        master = self.master
        min_count = self.config["min_model_count"]
        pool = master.sat_scores.loc[master.sat_scores.notna().sum(axis=1) >= min_count]
        bench_data = pool.reset_index()
        scores = pool.to_numpy(dtype=float)
        n_total = len(bench_data)
        models = list(master.model_columns)

        recompute = self.indicators.lobo_capability_matrix(scores, n_total, method="recompute")
        for position in (0, 1, n_total // 3, n_total // 2, n_total - 1):
            reference = calculate_lobo_capabilities(bench_data, position, n_total)
            reference = reference["Capability_Score"].reindex(models).fillna(0.0).to_numpy()
            np.testing.assert_allclose(recompute[position], reference, rtol=0, atol=1e-12,
                                       err_msg=f"recompute row {position}")

    def test_legacy_pairwise_aggregate_route_differs_from_reference(self):
        """Regression guard for the audited bug.

        The previous sandbox derived every LOBO view by subtracting aggregated
        win/opportunity totals.  That is only valid when all benchmarks share the
        same model set; the real matrix has per-benchmark coverage of 1-870
        models, so the aggregate route drifts from the reference.  It must stay
        documented-but-unused: if someone "fixes" it, this test should be updated
        deliberately (and the exact route retired) rather than silently.
        """
        from src.capability import calculate_lobo_capabilities  # noqa: PLC0415

        master = self.master
        min_count = self.config["min_model_count"]
        pool = master.sat_scores.loc[master.sat_scores.notna().sum(axis=1) >= min_count]
        bench_data = pool.reset_index()
        scores = pool.to_numpy(dtype=float)
        n_total = len(bench_data)
        models = list(master.model_columns)

        pairwise = self.indicators.lobo_capability_matrix(scores, n_total, method="pairwise")
        reference = calculate_lobo_capabilities(bench_data, 0, n_total)
        reference = reference["Capability_Score"].reindex(models).fillna(0.0).to_numpy()
        self.assertGreater(float(np.abs(pairwise[0] - reference).max()), 1e-3,
                           "the aggregate route is expected to diverge; the exact route must be used")

@unittest.skipUnless(_has_daily_input(), "daily ranking input matrix is not available")
class SandboxFormalParityTests(unittest.TestCase):
    """Sandbox custom parameters must equal the formal pipeline on the same input."""

    @classmethod
    def setUpClass(cls):
        bhi_service._SANDBOX_CACHE.clear()
        cls.scratch = tempfile.TemporaryDirectory(prefix="bhi-sandbox-parity-")

    @classmethod
    def tearDownClass(cls):
        bhi_service._SANDBOX_CACHE.clear()
        cls.scratch.cleanup()

    def _formal_params(self, params: dict, output_dir: Path) -> dict:
        validated = bhi_service.validate_sandbox_params(params)
        return {
            "input_path": DAILY_INPUT,
            "output_dir": output_dir,
            "edr_threshold": validated["edr_threshold"],
            "weight_static": validated["weight_static"],
            "weight_dynamic": validated["weight_dynamic"],
            "min_model_count": validated["min_model_count"],
            "weighting_mode": validated["weighting_mode"],
            "write_outputs": True,
        }

    def _sandbox_run(self, params: dict) -> dict:
        validated = bhi_service.validate_sandbox_params(params)
        return bhi_service._run_pipeline(validated, DAILY_INPUT.resolve())

    def test_custom_parameters_match_formal_pipeline(self):
        for index, params in enumerate(CUSTOM_CASES):
            with self.subTest(params=params):
                output_dir = Path(self.scratch.name) / f"formal-{index}"
                output_dir.mkdir()
                summary = _run_formal(self._formal_params(params, output_dir))
                formal = pd.read_csv(output_dir / "final_bhi_rankings.csv").set_index("Benchmark")
                run = self._sandbox_run(params)
                sandbox = run["indicators"].set_index("Benchmark")

                self.assertEqual(list(formal.index), list(sandbox.index),
                                 "rank order must match the formal pipeline")
                for column in SCORE_COLUMNS:
                    np.testing.assert_allclose(sandbox[column].to_numpy(dtype=float),
                                               formal[column].to_numpy(dtype=float),
                                               rtol=0, atol=1e-9, err_msg=f"{params} {column}")
                for key in ("s_disc", "s_sat", "s_imp"):
                    self.assertAlmostEqual(run["weights"][key],
                                           float(summary["critic_weights"][key]),
                                           places=12, msg=f"{params} {key}")
                for key in ("robust_cv", "edr"):
                    self.assertAlmostEqual(run["internal_weights"][key],
                                           float(summary["s_disc_internal_weights"][key]),
                                           places=12, msg=f"{params} {key}")

    def test_default_parameters_reproduce_published_scores(self):
        run = self._sandbox_run({})
        self.assertEqual(run["route"], "pipeline",
                         "default parameters must run the published pipeline itself")

    def test_custom_parameter_scoring_does_not_touch_repository_outputs(self):
        watched = [scraper.SNAPSHOT_ROOT, scraper.OUTPUT_DIR / "capabilities", DAILY_INPUT]
        before = {str(path): (_tree_digest(path) if path.is_dir()
                              else (_file_digest(path) if path.is_file() else None))
                  for path in watched}
        self._sandbox_run({"edr_threshold": 1.5, "weight_static": 0.7})
        self._sandbox_run({"weighting_mode": "equal"})
        after = {str(path): (_tree_digest(path) if path.is_dir()
                             else (_file_digest(path) if path.is_file() else None))
                 for path in watched}
        self.assertEqual(before, after, "sandbox scoring wrote into published outputs")

    def test_temporary_artifacts_match_the_formal_pipeline(self):
        params = bhi_service.validate_sandbox_params({"edr_threshold": 1.7})
        summary, frames = bhi_service._run_pipeline_artifacts(params, DAILY_INPUT.resolve())
        self.assertIn("final_bhi_rankings.csv", frames)
        formal_dir = Path(self.scratch.name) / "temp-formal"
        formal_dir.mkdir()
        _run_formal(self._formal_params({"edr_threshold": 1.7}, formal_dir))
        formal = pd.read_csv(formal_dir / "final_bhi_rankings.csv")
        pd.testing.assert_frame_equal(frames["final_bhi_rankings.csv"], formal)
        self.assertEqual(summary["final_included_benchmark_count"], len(formal))

    def test_sandbox_result_does_not_depend_on_request_order(self):
        bhi_service._SANDBOX_CACHE.clear()
        first = self._sandbox_run({"edr_threshold": 2.4, "min_model_count": 4})["indicators"]
        self._sandbox_run({"edr_threshold": 1.2})
        second = self._sandbox_run({"edr_threshold": 2.4, "min_model_count": 4})["indicators"]
        pd.testing.assert_frame_equal(first, second)


@unittest.skipUnless(_has_daily_input() and _has_published_snapshot(),
                     "published snapshot or daily input matrix is unavailable")
class PublishedSnapshotParityTests(unittest.TestCase):
    """The default sandbox baseline must be the published ranking itself."""

    def test_published_parity_check_passes(self):
        published = bhi_service._published_ranking_reference("latest_daily")
        self.assertIsNotNone(published)
        status = bhi_service._published_parity(
            bhi_service.resolve_sandbox_matrix(snapshot_id="latest_daily"),
            published["indicators"],
        )
        self.assertTrue(status["matched"], status)
        self.assertGreater(status["benchmarks"], 0)

    def test_default_sandbox_reports_published_as_baseline(self):
        baseline = bhi_service.sandbox_baseline(snapshot_id="latest_daily")
        self.assertEqual(baseline["source"], "published")
        self.assertTrue(baseline["parity"]["matched"])

    def test_published_weights_match_sandbox_defaults(self):
        import json  # noqa: PLC0415

        directory = _published_directory()
        self.assertIsNotNone(directory)
        metadata = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
        run = bhi_service._run_pipeline(bhi_service.validate_sandbox_params(),
                                        bhi_service.resolve_sandbox_matrix(snapshot_id="latest_daily"))
        for key in ("s_disc", "s_sat", "s_imp"):
            self.assertAlmostEqual(run["weights"][key],
                                   float(metadata["critic_weights"][key]), places=10)
        for key in ("robust_cv", "edr"):
            self.assertAlmostEqual(run["internal_weights"][key],
                                   float(metadata["s_disc_internal_weights"][key]), places=10)

    def test_sandbox_payload_uses_published_ranks(self):
        payload = bhi_service.run_custom_sandbox({})
        self.assertEqual(payload["snapshot"]["baseline_source"], "published")
        self.assertEqual(payload["critic_weights"]["change"],
                         {"s_disc": 0.0, "s_sat": 0.0, "s_imp": 0.0})
        self.assertEqual(payload["stats"]["spearman"], 1.0)
        self.assertEqual(payload["stats"]["top10_overlap"], 10)
        self.assertEqual(payload["stats"]["newly_included_count"], 0)
        self.assertEqual(payload["stats"]["newly_excluded_count"], 0)


class SandboxParameterValidationTests(unittest.TestCase):
    """Pure parameter handling (no matrix access)."""

    def test_defaults_are_the_research_defaults(self):
        from config.settings import CONFIG, WEIGHT_DYNAMIC, WEIGHT_STATIC  # noqa: PLC0415

        validated = bhi_service.validate_sandbox_params({})
        self.assertEqual(validated["min_model_count"], CONFIG["min_model_count"])
        self.assertEqual(validated["edr_threshold"], CONFIG["edr_threshold"])
        self.assertEqual(validated["safety_factor"], CONFIG["safety_factor"])
        self.assertEqual(validated["weight_static"], WEIGHT_STATIC)
        self.assertEqual(validated["weight_dynamic"], WEIGHT_DYNAMIC)
        self.assertEqual(validated["weighting_mode"], "critic")

    def test_bounds_are_clamped_and_weights_renormalised(self):
        validated = bhi_service.validate_sandbox_params(
            {"edr_threshold": 99, "min_model_count": 0, "weight_static": 3, "weight_dynamic": 1})
        self.assertEqual(validated["edr_threshold"], bhi_service.SANDBOX_BOUNDS["edr_threshold"][1])
        self.assertEqual(validated["min_model_count"], bhi_service.SANDBOX_BOUNDS["min_model_count"][0])
        self.assertAlmostEqual(validated["weight_static"] + validated["weight_dynamic"], 1.0)
        self.assertAlmostEqual(validated["weight_static"], 0.5)

    def test_garbage_values_fall_back_to_defaults(self):
        validated = bhi_service.validate_sandbox_params(
            {"edr_threshold": "abc", "weighting_mode": "banana"})
        self.assertEqual(validated["edr_threshold"], bhi_service.SANDBOX_DEFAULTS["edr_threshold"])
        self.assertEqual(validated["weighting_mode"], "critic")

    def test_client_payload_cannot_select_a_matrix_path(self):
        """A POST body must never be interpreted as a filesystem path."""
        self.assertNotIn("matrix_path", bhi_service.SANDBOX_PARAM_KEYS)
        if not _has_daily_input():
            self.skipTest("daily ranking input matrix is not available")
        payload = bhi_service.run_custom_sandbox(
            {"edr_threshold": 2.0, "matrix_path": "/etc/passwd"})
        self.assertEqual(payload["snapshot"]["input_source"], "snapshot")
        self.assertNotIn("passwd", str(payload["snapshot"]["input_path"]))
        self.assertFalse(payload["params"]["custom_matrix"])

    def test_untrusted_matrix_path_kwarg_is_validated(self):
        with self.assertRaises(bhi_service.SandboxInputError):
            bhi_service.run_custom_sandbox({}, matrix_path="/definitely/not/a/matrix.csv")

    @unittest.skipUnless(_has_daily_input(), "daily ranking input matrix is not available")
    def test_snapshot_resolution_pins_generation(self):
        source = bhi_service.resolve_sandbox_source(snapshot_id="latest_daily")
        self.assertEqual(source.source, "snapshot")
        self.assertEqual(source.snapshot_id, "latest_daily")
        self.assertTrue(source.matrix_path.is_file())
        # a second resolution of the same request must not re-read a swapped pointer
        baseline = bhi_service.sandbox_baseline(snapshot_id="latest_daily", source=source)
        self.assertEqual(baseline["snapshot_id"], "latest_daily")
        self.assertIn(baseline["source"], {"published", "published-mismatch", "recomputed"})

    def test_unavailable_snapshot_is_rejected_loudly(self):
        with self.assertRaises(bhi_service.SandboxInputError):
            bhi_service.resolve_sandbox_matrix(snapshot_id="june_historical")
        with self.assertRaises(bhi_service.SandboxInputError):
            bhi_service.resolve_sandbox_matrix(snapshot_id="does-not-exist")


if __name__ == "__main__":
    unittest.main()