"""Unit tests for sub-voxel `surface-m7` sheet tracer and VC3D `tifxyz` exporter."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from scipy.ndimage import gaussian_filter  # noqa: F401
    HAS_SCI = True
except Exception:
    HAS_SCI = False

if HAS_SCI:
    from herculaneum_v2.surface_m7 import (
        compute_fold_proof_metrics_m7,
        compute_high_z_anomaly_sheet,
        compute_structure_tensor_normals_2d,
        export_tifxyz_mesh,
        extract_surface_volume_17,
        find_cleanest_wrap_seeds_m7,
        trace_subvoxel_sheet_m7,
    )


@unittest.skipUnless(HAS_SCI, "numpy/scipy required")
class TestSurfaceM7Tracer(unittest.TestCase):
    def test_structure_tensor_normals_and_curved_sheet_lock(self) -> None:
        # Build a synthetic 3D slab with a gently curved sheet y(x, z) = 64 + 6*sin((x-64)/30) + 0.04*(z-48)
        D, H, W = 96, 128, 128
        zz, yy, xx = np.meshgrid(
            np.arange(D, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )
        y_true = 64.0 + 6.0 * np.sin((xx - 64.0) / 30.0) + 0.04 * (zz - 48.0)
        dist = np.abs(yy - y_true)
        surf_slab = np.clip(240.0 * np.exp(-0.5 * (dist / 1.3) ** 2), 0, 255).astype(np.uint8)
        ct_slab = np.clip(150.0 * np.exp(-0.5 * (dist / 2.2) ** 2) + 25.0, 0, 255).astype(np.uint8)

        ny, nx, coh = compute_structure_tensor_normals_2d(surf_slab[48])
        self.assertGreater(float(coh[64, 64]), 0.85)
        self.assertGreater(abs(float(ny[64, 64])), 0.90)

        surf_zyx, surf_nrm, ct_sheet, qa = trace_subvoxel_sheet_m7(
            surf_slab, ct_slab, seed_zyx_local=(48, 66, 64), u_len=64, v_len=80, search_r=3.5
        )
        self.assertEqual(surf_zyx.shape, (64, 80, 3))
        self.assertEqual(surf_nrm.shape, (64, 80, 2))
        self.assertEqual(ct_sheet.shape, (64, 80))
        self.assertGreater(qa["is_fold_free"], 0.5)
        self.assertGreater(qa["locked_frac"], 0.90)

        # Check sub-voxel accuracy against true analytical surface inside interior [8:-8, 8:-8]
        z_in = surf_zyx[8:-8, 8:-8, 0]
        y_in = surf_zyx[8:-8, 8:-8, 1]
        x_in = surf_zyx[8:-8, 8:-8, 2]
        y_gt = 64.0 + 6.0 * np.sin((x_in - 64.0) / 30.0) + 0.04 * (z_in - 48.0)
        mae = float(np.mean(np.abs(y_in - y_gt)))
        self.assertLess(mae, 0.45, f"Sub-voxel lock MAE too high: {mae:.3f}")

        # Verify SV17 extraction + high-Z anomaly helper
        sv17 = extract_surface_volume_17(ct_slab, surf_zyx, surf_nrm)
        self.assertEqual(sv17.shape, (17, 64, 80))
        anom = compute_high_z_anomaly_sheet(sv17)
        self.assertEqual(anom.shape, (64, 80))

    def test_fold_detector_catches_hairpin(self) -> None:
        U, V = 40, 80
        surf = np.zeros((U, V, 3), dtype=np.float32)
        surf[:, :, 0] = np.arange(U)[:, None]
        # Hairpin U-turn halfway across V
        x_half = np.concatenate([np.arange(40), np.arange(39, -1, -1)])
        surf[:, :, 2] = x_half[None, :]
        surf[:, :, 1] = 50.0 + np.linspace(0.0, 2.0, V)[None, :]
        fm = compute_fold_proof_metrics_m7(surf)
        self.assertEqual(fm["is_fold_free"], 0.0)
        self.assertGreater(fm["reversal_frac"], 0.35)

    def test_seed_discovery_and_tifxyz_export(self) -> None:
        H, W = 256, 256
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        # Parallel wraps every 14 voxels
        surf = np.clip(220.0 * (0.5 + 0.5 * np.cos(2.0 * np.pi * yy / 14.0)), 0, 255).astype(np.uint8)
        ct = np.full((H, W), 120, dtype=np.uint8)
        seeds = find_cleanest_wrap_seeds_m7(surf, ct, n_seeds=3, min_sep=40, border=32)
        self.assertGreaterEqual(len(seeds), 2)

        try:
            import tifffile  # noqa: F401
        except Exception:
            return
        with tempfile.TemporaryDirectory() as td:
            world = np.zeros((100, 120, 3), dtype=np.float32)
            world[:, :, 0] = 1000.0 + np.arange(100)[:, None]
            world[:, :, 1] = 2000.0 + np.arange(120)[None, :] * 0.1
            world[:, :, 2] = 3000.0 + np.arange(120)[None, :]
            out_dir = export_tifxyz_mesh(Path(td) / "mesh", world, voxel_size_um=9.6, scale=0.05, uuid="unit_test")
            self.assertTrue((out_dir / "x.tif").exists())
            self.assertTrue((out_dir / "y.tif").exists())
            self.assertTrue((out_dir / "z.tif").exists())
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["format"], "tifxyz")
            self.assertGreater(meta["area_cm2"], 0.0)


if __name__ == "__main__":
    unittest.main()
