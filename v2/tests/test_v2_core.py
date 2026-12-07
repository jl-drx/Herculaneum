"""Unit tests for Herculaneum 2.0 core scientific gates and Colab utilities.

Runnable with Python standard library ``python -m unittest discover -s v2/tests -v``
(and ``pytest``) with zero heavy dependencies on local Windows hosts.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
import urllib.error

from herculaneum_v2.catalog import FRONTIER_MODELS, TARGET_SCROLLS
from herculaneum_v2.colab_runtime import (
    AtomicCheckpointManager,
    MissingS3ObjectError,
    TransientFetchError,
    fetch_s3_bytes_safe,
    select_gpu_profile,
)
from herculaneum_v2.leakage_guard import (
    GRAND_PRIZE_2027_VOLUMES,
    LeakageGuard,
    LeakageViolationError,
)
from herculaneum_v2.metrics import (
    anti_bleed_ratio,
    average_precision,
    blank_papyrus_fpr,
    direction_asymmetry,
    equal_parent_summary,
    evaluate_region,
    fpr_at_fixed_recall,
    per_stream_loss_weights,
    roc_auc,
)


class TestLeakageGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = LeakageGuard(safety_margin_voxels=256)

    def test_all_13_grand_prize_volumes_registered(self) -> None:
        self.assertEqual(len(GRAND_PRIZE_2027_VOLUMES), 13)
        reg = self.guard.lookup("PHerc0800")
        self.assertIsNotNone(reg)
        assert reg is not None
        self.assertEqual(reg.shape_zyx, (24298, 9867, 9867))
        self.assertEqual(reg.z_reserved_start, 16198)

    def test_allows_lower_two_thirds_outside_margin(self) -> None:
        # PHerc0800 reserved starts at 16198; with 256 margin cutoff is 15942
        self.guard.assert_training_bbox_allowed(
            "PHerc0800", (1000, 1000, 1000, 15941, 2000, 2000), volume_id="20250521135224"
        )

    def test_blocks_bbox_entering_margin_or_top_third(self) -> None:
        with self.assertRaises(LeakageViolationError):
            self.guard.assert_training_bbox_allowed(
                "PHerc0800", (15000, 0, 0, 15943, 512, 512), volume_id="20250521135224"
            )
        with self.assertRaises(LeakageViolationError):
            self.guard.assert_training_bbox_allowed(
                "PHerc0125", (14000, 0, 0, 14512, 512, 512), volume_id="20250821151825"
            )

    def test_blocks_holdout_scroll_and_alternate_scan(self) -> None:
        with self.assertRaises(LeakageViolationError):
            self.guard.assert_training_bbox_allowed("PHerc. 0841", (0, 0, 0, 128, 128, 128))
        with self.assertRaises(LeakageViolationError):
            self.guard.assert_training_bbox_allowed(
                "PHerc0800", (100, 100, 100, 228, 228, 228), volume_id="99999999999999"
            )

    def test_points_check_includes_crop_half_side(self) -> None:
        # PHerc0268 reserved z_start = 9888, safety_margin = 256, crop_half_side = 128 -> cutoff = 9504
        n = self.guard.assert_training_points_allowed(
            "PHerc0268", [[9500, 1000, 1000]], volume_id="20251110183117", crop_half_side=128
        )
        self.assertEqual(n, 1)
        with self.assertRaises(LeakageViolationError):
            self.guard.assert_training_points_allowed(
                "PHerc0268", [[9505, 1000, 1000]], volume_id="20251110183117", crop_half_side=128
            )

    def test_non_reserved_scroll_passes_manifest_audit(self) -> None:
        report = self.guard.audit_manifest([
            {"scroll": "PHerc1667", "bbox_zyx": [10000, 0, 0, 12000, 512, 512]},
            {"scroll": "PHerc0483B", "points_zyx": [[11000, 2000, 2000]]},
        ])
        self.assertEqual(report["status"], "PASS")


class TestMetrics(unittest.TestCase):
    def test_ranking_metrics_and_one_class_preservation(self) -> None:
        self.assertAlmostEqual(average_precision([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) or 0.0, 1.0)
        self.assertAlmostEqual(roc_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) or 0.0, 1.0)
        self.assertIsNone(average_precision([0.1, 0.2, 0.3], [0, 0, 0]))
        self.assertIsNone(roc_auc([0.1, 0.2, 0.3], [0, 0, 0]))

    def test_equal_parent_summary_weights_parents_equally(self) -> None:
        r1 = evaluate_region("ScrollA", "seg1", [0.9, 0.1], [1, 0])  # AP 1.0
        r2 = evaluate_region("ScrollA", "seg2", [0.9, 0.1], [1, 0])  # AP 1.0
        r3 = evaluate_region("ScrollA", "blank", [0.2, 0.8], [0, 0])  # one-class, FPR 0.5
        r4 = evaluate_region("ScrollB", "seg1", [0.1, 0.9], [1, 0])  # AP 0.5
        summary = equal_parent_summary([r1, r2, r3, r4])
        self.assertEqual(summary["n_parents"], 2)
        self.assertEqual(summary["n_one_class_total"], 1)
        self.assertAlmostEqual(float(summary["equal_parent_ap"]), 0.75)  # mean(1.0, 0.5)

    def test_fpr_bleed_and_direction_asymmetry(self) -> None:
        self.assertAlmostEqual(blank_papyrus_fpr([0.1, 0.4, 0.6, 0.9], threshold=0.5), 0.5)
        thresh, fpr = fpr_at_fixed_recall([0.9, 0.7, 0.6, 0.2], [0.8, 0.5, 0.1, 0.0], target_recall=0.5)
        self.assertAlmostEqual(thresh, 0.7)
        self.assertAlmostEqual(fpr, 0.25)

        bleed = anti_bleed_ratio([0.8, 0.9], [0.1, 0.1])
        self.assertGreater(bleed["recto_to_neighbor_ratio"], 8.0)
        self.assertLess(bleed["bleed_fraction"], 0.15)

        asym = direction_asymmetry([0.9, 0.8, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1], top_fraction=0.5)
        self.assertAlmostEqual(asym["fwd_dominance_gap"], 0.75)

    def test_per_stream_loss_weights_invariant_to_added_stream_size(self) -> None:
        w_small = per_stream_loss_weights({"orig": 64, "added": 64}, {"orig": 0.5, "added": 0.5})
        w_large = per_stream_loss_weights({"orig": 64, "added": 256}, {"orig": 0.5, "added": 0.5})
        # Original stream per-pixel weight must stay IDENTICAL despite 4x larger added stream
        self.assertAlmostEqual(w_small["orig"], w_large["orig"])
        # Total stream weight sums to fixed coefficient 0.5 each
        self.assertAlmostEqual(w_large["orig"] * 64, 0.5)
        self.assertAlmostEqual(w_large["added"] * 256, 0.5)


class TestColabRuntimeAndCatalog(unittest.TestCase):
    def test_gpu_profiles(self) -> None:
        self.assertEqual(select_gpu_profile("NVIDIA A100-SXM4-40GB", 40.0).precision, "bfloat16")
        self.assertEqual(select_gpu_profile("NVIDIA L4", 24.0).stos_batch_size, 4)
        self.assertEqual(select_gpu_profile("Tesla T4", 15.0).precision, "float16")

    def test_safe_s3_fetch_distinguishes_nosuchkey_from_503(self) -> None:
        def fake_404_nosuchkey(req, timeout=10):
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", {}, io.BytesIO(b"<Error><Code>NoSuchKey</Code></Error>")
            )

        def fake_503(req, timeout=10):
            raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, io.BytesIO(b"busy"))

        with self.assertRaises(MissingS3ObjectError):
            fetch_s3_bytes_safe("https://example.invalid/chunk", max_retries=0, opener=fake_404_nosuchkey)
        with self.assertRaises(TransientFetchError):
            fetch_s3_bytes_safe("https://example.invalid/chunk", max_retries=0, opener=fake_503)

    def test_atomic_checkpoint_manager_tracks_best_and_prunes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AtomicCheckpointManager(Path(tmp) / "run1", keep_last_k=2)
            mgr.save_blob(100, b"w100", metric_value=0.50)
            mgr.save_blob(200, b"w200", metric_value=0.72)
            mgr.save_blob(300, b"w300", metric_value=0.68)

            self.assertFalse((Path(tmp) / "run1" / "step_0000100.pt").exists())
            self.assertTrue((Path(tmp) / "run1" / "step_0000200.pt").exists())
            self.assertTrue((Path(tmp) / "run1" / "step_0000300.pt").exists())
            self.assertEqual((Path(tmp) / "run1" / "best.pt").read_bytes(), b"w200")
            self.assertEqual(mgr.latest_checkpoint(), Path(tmp) / "run1" / "step_0000300.pt")
            idx = json.loads((Path(tmp) / "run1" / "checkpoint_index.json").read_text())
            self.assertEqual(idx["best"]["step"], 200)

    def test_catalog_integrity(self) -> None:
        self.assertIn("stos", FRONTIER_MODELS)
        self.assertIn("dinovol_8um", FRONTIER_MODELS)
        self.assertIn("reader_v4", FRONTIER_MODELS)
        self.assertIn("argus_v3", FRONTIER_MODELS)
        fl_count = sum(1 for t in TARGET_SCROLLS if t.first_letters_2027)
        gp_count = sum(1 for t in TARGET_SCROLLS if t.grand_prize_2027)
        self.assertEqual(fl_count, 17)
        self.assertEqual(gp_count, 13)

    def test_plinius_submit_pr2857_and_certificate(self) -> None:
        from herculaneum_v2.plinius_submit import (
            PliniusV3Manifest,
            PliniusV3MemberSpec,
            generate_prize_audit_certificate,
        )

        m = PliniusV3Manifest(
            crop_side_voxels=128,
            max_voxel_spacing_um=9.6,
            members=[PliniusV3MemberSpec("s1", "plinius_dino_9p6", "/tmp/s1.pt", 0.6)],
        )
        self.assertAlmostEqual(m.assert_pr2857_compliant(), 1.2288, places=4)
        with self.assertRaises(ValueError):
            PliniusV3Manifest(crop_side_voxels=320, max_voxel_spacing_um=9.6).assert_pr2857_compliant()

        with tempfile.TemporaryDirectory() as tmp:
            cert_path = Path(tmp) / "CERT.json"
            cert = generate_prize_audit_certificate(
                m,
                training_scrolls=["PHerc1667", "PHerc0139", "PHercParis4", "PHerc0500P2"],
                eval_metrics={"equal_parent_ap": 0.85},
                out_path=cert_path,
            )
            self.assertEqual(cert["pr2857_crop_compliance"]["status"], "PASS")
            self.assertEqual(cert["pr2836_foundation_models"]["status"], "PASS")
            self.assertEqual(cert["gate1_zero_leakage"]["status"], "PASS")
            self.assertTrue(cert_path.exists())

    def test_pr2857_dynamic_crop_guard_and_concentric_subcrop(self) -> None:
        from herculaneum_v2.plinius_submit import center_subcrop_3d, resolve_pr2857_crop_side

        # 224^3 fits cleanly at 8.64 um (1.935 mm) and 9.60 um (2.150 mm) <= 2.50 mm
        s96, mm96 = resolve_pr2857_crop_side(224, 9.6)
        self.assertEqual(s96, 224)
        self.assertAlmostEqual(mm96, 2.1504, places=4)

        # Coarser 12.0 um scan automatically steps down from 224 -> 192 (2.304 mm <= 2.50 mm)
        s12, mm12 = resolve_pr2857_crop_side(224, 12.0)
        self.assertEqual(s12, 192)
        self.assertLessEqual(mm12, 2.50)

        # Concentric subcrop extracts exact centered region strictly inside single 224^3 crop
        class _DummyCube:
            shape = (224, 224, 224)

            def __getitem__(self, item: tuple[slice, slice, slice]) -> tuple[slice, slice, slice]:
                return item

        sl128 = center_subcrop_3d(_DummyCube(), 128)
        self.assertEqual(sl128, (slice(48, 176), slice(48, 176), slice(48, 176)))
        sl160 = center_subcrop_3d(_DummyCube(), 160)
        self.assertEqual(sl160, (slice(32, 192), slice(32, 192), slice(32, 192)))
        with self.assertRaises(ValueError):
            center_subcrop_3d(_DummyCube(), 256)

    def test_v6_robust_norm_and_detached_ribbon_miner(self) -> None:
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed")
        from herculaneum_v2.dinovol_loader import robust_normalize_ct_3d
        from herculaneum_v2.plinius import augment_3d_crop_synchrotron_v6, sample_detached_ribbon_negatives

        # 1. Official Normalize("robust") produces finite centered output and handles constant/empty crops
        rng = np.random.default_rng(7)
        vol = rng.integers(80, 180, size=(24, 24, 24), dtype=np.uint8)
        vol[:4, :, :] = 0
        rn = robust_normalize_ct_3d(vol)
        self.assertTrue(np.all(np.isfinite(rn)))
        self.assertLess(abs(float(np.median(rn[vol > 0]))), 0.1)
        rn_const = robust_normalize_ct_3d(np.full((16, 16, 16), 100, dtype=np.uint8))
        self.assertTrue(np.all(np.isfinite(rn_const)))

        # 2. Detached ribbon miner finds floating bright ribbon inside air cavity while excluding ink radius
        cav = np.full((24, 24, 24), 0.05, dtype=np.float32)
        cav[12, 12, 12] = 0.65  # isolated floating papyrus ribbon voxel surrounded by 100% air
        val_m = np.ones((24, 24, 24), dtype=bool)
        pts_far = sample_detached_ribbon_negatives(cav, val_m, np.array([[1.0, 1.0, 1.0]], dtype=np.float32), max_samples=8, min_dist_to_ink=8.0)
        self.assertEqual(pts_far.shape[0], 1)
        pts_near = sample_detached_ribbon_negatives(cav, val_m, np.array([[12.0, 12.0, 12.0]], dtype=np.float32), max_samples=8, min_dist_to_ink=8.0)
        self.assertEqual(pts_near.shape[0], 0)

        # 3. Synchrotron physics augmentation preserves masked zeros and point bounds
        ct_aug, vm, pts_c = augment_3d_crop_synchrotron_v6(vol, np.array([[10.0, 12.0, 14.0]], dtype=np.float32), is_native_113kev=False)
        self.assertEqual(ct_aug.shape, vol.shape)
        self.assertEqual(float(ct_aug[~vm].max()), 0.0)
        self.assertTrue(np.all((pts_c >= 0.0) & (pts_c <= 23.0)))


if __name__ == "__main__":
    unittest.main()
