from __future__ import annotations

import sys
import tempfile
import unittest
import logging
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import build_model
from models.blocks import BasisDirectionalWeightHead
from models.reconstruction import DifferentiableBicubicReconstructionLayer
from models.sparse_reconstruction import DifferentiableSparseReconstructionLayer
from losses import build_distillation_loss, build_loss
from datasets.paired_image_dataset import OnTheFlyTunnelDataset, _canonical_pair_key, _estimate_patch_difficulty
from train import (
    build_teacher_bundle,
    build_progressive_auxiliary_bundle,
    compute_progressive_auxiliary_loss,
    compute_progressive_validation_metrics,
)
from utils import (
    blend_compatible_states,
    count_parameters,
    load_checkpoint,
    make_compatible_checkpoint_state,
    save_checkpoint,
    save_image,
)
from utils.tta import apply_x8_transform, forward_x8_self_ensemble, invert_x8_transform
from utils.training import apply_train_stage_config, configure_model_trainable_modules


class ReconstructionLayerTests(unittest.TestCase):
    def test_fixed_weights_are_normalized_and_constant_preserving(self) -> None:
        layer = DifferentiableBicubicReconstructionLayer(scale=4)
        fixed_weights = layer.get_fixed_weights(
            batch_size=2,
            height=5,
            width=7,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(fixed_weights.shape, (2, 16, 16, 5, 7))
        torch.testing.assert_close(
            fixed_weights.sum(dim=1),
            torch.ones(2, 16, 5, 7),
            atol=1e-5,
            rtol=1e-5,
        )

        lr = torch.ones(1, 3, 5, 7)
        output, details = layer(lr, mode="fixed_bicubic", return_details=True)
        self.assertEqual(output.shape, (1, 3, 20, 28))
        torch.testing.assert_close(output, torch.ones_like(output), atol=1e-5, rtol=1e-5)
        self.assertEqual(details["mode"], "fixed_bicubic")

    def test_hybrid_with_zero_gate_matches_fixed_bicubic(self) -> None:
        layer = DifferentiableBicubicReconstructionLayer(scale=2)
        lr = torch.rand(1, 3, 6, 8)
        adaptive_logits = torch.randn(1, 16 * 4, 6, 8)
        zero_gate = torch.zeros(1, 4, 6, 8)

        fixed_output = layer(lr, mode="fixed_bicubic")
        hybrid_output = layer(
            lr,
            adaptive_logits=adaptive_logits,
            mode="hybrid",
            blend_map=zero_gate,
        )
        torch.testing.assert_close(hybrid_output, fixed_output, atol=1e-6, rtol=1e-6)

    def test_sparse_reconstruction_constant_input_remains_constant(self) -> None:
        layer = DifferentiableSparseReconstructionLayer(scale=2, num_support_points=8)
        lr = torch.ones(1, 3, 6, 8)
        offsets = torch.zeros(1, 4, 8, 2, 6, 8)
        weight_logits = torch.randn(1, 4, 8, 6, 8)
        output, details = layer(lr, sample_offsets=offsets, weight_logits=weight_logits, return_details=True)
        self.assertEqual(output.shape, (1, 3, 12, 16))
        torch.testing.assert_close(output, torch.ones_like(output), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            details["weights"].sum(dim=1),
            torch.ones(1, 4, 6, 8),
            atol=1e-5,
            rtol=1e-5,
        )


class DistillationLossTests(unittest.TestCase):
    def test_distillation_loss_is_zero_when_student_matches_teacher(self) -> None:
        distill = build_distillation_loss(
            {
                "enabled": True,
                "image_weight": 0.25,
                "luma_weight": 0.15,
                "edge_weight": 0.08,
                "weight_weight": 0.06,
                "adaptive_weight_weight": 0.03,
            }
        )
        self.assertIsNotNone(distill)
        prediction = torch.rand(1, 3, 16, 16)
        details = {
            "weights": torch.rand(1, 16, 4, 8, 8),
            "adaptive_weights": torch.rand(1, 16, 4, 8, 8),
        }
        loss_dict = distill(prediction, prediction, details, details)
        torch.testing.assert_close(loss_dict["loss"], torch.tensor(0.0), atol=1e-7, rtol=1e-7)

    def test_combined_loss_supports_y_ssim_and_contrast_terms(self) -> None:
        criterion = build_loss(
            {
                "pixel_weight": 1.0,
                "luma_weight": 0.2,
                "ssim_weight": 0.1,
                "y_ssim_weight": 0.15,
                "edge_weight": 0.05,
                "contrast_weight": 0.08,
                "directional_weight": 0.04,
                "structure_fidelity_weight": 0.03,
            }
        )
        prediction = torch.rand(1, 3, 16, 16)
        loss_dict = criterion(prediction, prediction)
        self.assertIn("y_ssim_loss", loss_dict)
        self.assertIn("contrast_loss", loss_dict)
        self.assertIn("directional_loss", loss_dict)
        self.assertIn("structure_fidelity_loss", loss_dict)
        torch.testing.assert_close(loss_dict["y_ssim_loss"], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(loss_dict["contrast_loss"], torch.tensor(0.0), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(loss_dict["directional_loss"], torch.tensor(0.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(loss_dict["structure_fidelity_loss"], torch.tensor(0.0), atol=1e-6, rtol=1e-6)

    def test_progressive_auxiliary_loss_matches_downsampled_stage_target(self) -> None:
        config = {
            "loss": {"pixel_weight": 1.0},
            "train": {
                "progressive_auxiliary": {
                    "enabled": True,
                    "weight": 0.25,
                    "target_mode": "bicubic_downsample",
                    "loss": {"pixel_weight": 1.0},
                }
            },
        }
        auxiliary_criterion, auxiliary_cfg = build_progressive_auxiliary_bundle(config)
        self.assertIsNotNone(auxiliary_criterion)
        self.assertIsNotNone(auxiliary_cfg)

        hr = torch.rand(1, 3, 32, 32)
        stage1_prediction = F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)
        loss_dict = compute_progressive_auxiliary_loss(
            {"stage1_prediction": stage1_prediction},
            hr,
            auxiliary_criterion,
            auxiliary_cfg,
        )
        expected_target = F.interpolate(
            hr,
            size=stage1_prediction.shape[-2:],
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        expected_raw = auxiliary_criterion(stage1_prediction, expected_target)["loss"]
        torch.testing.assert_close(loss_dict["raw_loss"], expected_raw.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(loss_dict["loss"], 0.25 * expected_raw.detach(), atol=1e-6, rtol=1e-6)

    def test_progressive_validation_metrics_split_stage1_and_stage2(self) -> None:
        hr = torch.rand(1, 3, 32, 32)
        prediction = hr.clone()
        stage1_prediction = F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)
        metrics = compute_progressive_validation_metrics(
            prediction,
            {"stage1_prediction": stage1_prediction},
            hr,
            shave_border=4,
            data_range=1.0,
            lpips_metric=None,
            metric_space="y",
        )
        self.assertIn("stage1_psnr", metrics)
        self.assertIn("stage2_psnr", metrics)
        self.assertGreater(metrics["stage2_psnr"], 60.0)
        self.assertGreater(metrics["stage1_psnr"], 60.0)

    def test_build_teacher_bundle_falls_back_to_resume_checkpoint(self) -> None:
        teacher_config = {
            "name": "AdaptiveSparseKernelSRNet",
            "in_channels": 3,
            "out_channels": 3,
            "feat_channels": 24,
            "cond_dim": 16,
            "num_blocks": 4,
            "upscale": 4,
            "ablation_mode": "weight_predictor",
            "default_task_mode": "sr_only",
            "enable_sharpen_head": False,
            "enable_denoise_head": False,
            "num_support_points": 8,
            "num_sparse_experts": 4,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "teacher_resume.pth"
            teacher_model = build_model(teacher_config)
            save_checkpoint({"model": teacher_model.state_dict()}, checkpoint_path)

            config = {
                "model": {
                    **teacher_config,
                    "enable_structure_adapter": True,
                    "structure_adapter_hidden_dim": 16,
                    "structure_adapter_expert_scale": 0.1,
                    "structure_adapter_gate_scale": 0.1,
                    "structure_adapter_weight_scale": 0.1,
                },
                "train": {
                    "resume": str(checkpoint_path),
                    "distillation": {
                        "enabled": True,
                        "teacher_checkpoint": "",
                        "teacher_model": {
                            "enable_structure_adapter": False,
                        },
                        "image_weight": 0.1,
                    },
                },
            }
            teacher_model_loaded, distill_criterion, distill_cfg = build_teacher_bundle(
                config,
                torch.device("cpu"),
                logging.getLogger("teacher_bundle_test"),
            )

        self.assertIsNotNone(teacher_model_loaded)
        self.assertIsNotNone(distill_criterion)
        self.assertIsNotNone(distill_cfg)
        self.assertIsNone(getattr(teacher_model_loaded, "structure_adapter", None))


class HardMiningTests(unittest.TestCase):
    def test_patch_difficulty_prefers_edges_over_flat_regions(self) -> None:
        flat = torch.full((32, 32, 3), 0.5, dtype=torch.float32).numpy()
        striped = flat.copy()
        striped[:, ::2, :] = 1.0
        striped[:, 1::2, :] = 0.0
        self.assertGreater(_estimate_patch_difficulty(striped), _estimate_patch_difficulty(flat))

    def test_patch_difficulty_supports_structure_weighting(self) -> None:
        flat = torch.full((32, 32, 3), 0.5, dtype=torch.float32).numpy()
        line_art = flat.copy()
        line_art[::3, :, :] = 1.0
        boosted = _estimate_patch_difficulty(
            line_art,
            {"structure_weight": 1.5, "directionality_weight": 0.7},
        )
        baseline = _estimate_patch_difficulty(flat)
        self.assertGreater(boosted, baseline)

    def test_patch_difficulty_supports_periodic_and_stroke_weighting(self) -> None:
        flat = torch.full((64, 64, 3), 0.5, dtype=torch.float32).numpy()
        checker = flat.copy()
        checker[::4, :, :] = 1.0
        checker[:, ::4, :] = 0.0
        boosted = _estimate_patch_difficulty(
            checker,
            {"periodicity_weight": 0.5, "stroke_weight": 0.4},
        )
        baseline = _estimate_patch_difficulty(flat, {"periodicity_weight": 0.5, "stroke_weight": 0.4})
        self.assertGreater(boosted, baseline)

    def test_dataset_source_repeat_map_oversamples_target_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            df2k_dir = root / "df2k"
            urban_dir = root / "urban"
            df2k_dir.mkdir(parents=True, exist_ok=True)
            urban_dir.mkdir(parents=True, exist_ok=True)

            save_image(torch.rand(3, 24, 24), df2k_dir / "df2k.png")
            save_image(torch.rand(3, 24, 24), urban_dir / "urban.png")

            dataset = OnTheFlyTunnelDataset(
                hr_dirs=[str(df2k_dir), str(urban_dir)],
                patch_size=16,
                scale=4,
                repeat=1,
                augment=False,
                degradation_preset="bicubic",
                source_repeat_map={str(urban_dir): 3},
            )

            self.assertEqual(len(dataset.files), 4)
            df2k_count = sum(1 for path in dataset.files if path.parent == df2k_dir)
            urban_count = sum(1 for path in dataset.files if path.parent == urban_dir)
            self.assertEqual(df2k_count, 1)
            self.assertEqual(urban_count, 3)

    def test_canonical_pair_key_strips_scale_suffix(self) -> None:
        self.assertEqual(_canonical_pair_key("baboonx4", 4), "baboon")
        self.assertEqual(_canonical_pair_key("img001x2", 2), "img001")
        self.assertEqual(_canonical_pair_key("comic_panel_x4", 4), "comic_panel")
        self.assertEqual(_canonical_pair_key("AisazuNihaIrarenai_LRBI_x4", 4), "AisazuNihaIrarenai")
        self.assertEqual(_canonical_pair_key("urban_sample", 4), "urban_sample")


class SelfEnsembleTests(unittest.TestCase):
    def test_x8_transform_round_trip_restores_tensor(self) -> None:
        tensor = torch.arange(1 * 3 * 5 * 7, dtype=torch.float32).view(1, 3, 5, 7)
        for op in range(8):
            restored = invert_x8_transform(apply_x8_transform(tensor, op), op)
            torch.testing.assert_close(restored, tensor)

    def test_x8_self_ensemble_matches_transform_equivariant_forward(self) -> None:
        tensor = torch.rand(1, 3, 6, 8)

        def forward_fn(batch: torch.Tensor) -> torch.Tensor:
            return batch * 1.5 + 0.25

        ensembled = forward_x8_self_ensemble(tensor, forward_fn)
        expected = forward_fn(tensor)
        torch.testing.assert_close(ensembled, expected, atol=1e-6, rtol=1e-6)


class CheckpointLoadingTests(unittest.TestCase):
    def test_prefer_ema_loads_ema_weights_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "ema_checkpoint.pth"
            save_checkpoint(
                {
                    "model": {"weight": torch.tensor([[1.0]])},
                    "ema_model": {"weight": torch.tensor([[2.0]])},
                },
                checkpoint_path,
            )

            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(0.0)
            checkpoint = load_checkpoint(model, checkpoint_path, prefer_ema=True)

            self.assertTrue(checkpoint["loaded_from_ema"])
            torch.testing.assert_close(model.weight.data.view(-1), torch.tensor([2.0]))

    def test_load_checkpoint_falls_back_to_model_weights_when_ema_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "plain_checkpoint.pth"
            save_checkpoint({"model": {"weight": torch.tensor([[3.0]])}}, checkpoint_path)

            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(0.0)
            checkpoint = load_checkpoint(model, checkpoint_path, prefer_ema=True)

            self.assertFalse(checkpoint["loaded_from_ema"])
            torch.testing.assert_close(model.weight.data.view(-1), torch.tensor([3.0]))


class WeightPredictorModelTests(unittest.TestCase):
    @staticmethod
    def _build_model(scale: int, ablation_mode: str = "hybrid_router", task_mode: str = "auto") -> torch.nn.Module:
        return build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": scale,
                "ablation_mode": ablation_mode,
                "cubic_a": -0.75,
                "router_prior_mix": 0.55,
                "complexity_temperature": 6.0,
                "default_task_mode": task_mode,
                "enable_sharpen_head": True,
                "enable_denoise_head": True,
                "sr_strength": 1.0,
                "sharpen_strength": 0.35,
                "denoise_strength": 0.35,
                "env_strength": 0.25,
                "residual_scale": 0.1,
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 10,
                "directional_prior_strength": 0.55,
            }
        )

    def test_model_supports_x2_and_x4_and_preserves_weight_sum(self) -> None:
        for scale in (2, 4):
            model = self._build_model(scale=scale, ablation_mode="hybrid_router")
            model.eval()
            lr = torch.rand(2, 3, 8, 10)
            output, details = model(lr, return_details=True)

            self.assertEqual(output.shape, (2, 3, 8 * scale, 10 * scale))
            self.assertEqual(details["weights"].shape, (2, 16, scale * scale, 8, 10))
            self.assertEqual(details["adaptive_weights"].shape, (2, 16, scale * scale, 8, 10))
            self.assertEqual(details["environment_stats"].shape, (2, 3))
            self.assertEqual(details["scene_scores"].shape, (2, 4))
            self.assertEqual(details["task_coefficients"].shape, (2, 3))
            self.assertEqual(details["detail_prior"].shape, (2, 1, 8, 10))
            self.assertEqual(details["denoise_prior"].shape, (2, 1, 8, 10))
            self.assertEqual(details["directional_priors"].shape, (2, 4, 8, 10))
            self.assertEqual(details["blend_map"].shape, (2, scale * scale, 8, 10))
            self.assertEqual(details["complexity_prior"].shape, (2, scale * scale, 8, 10))
            self.assertEqual(details["learned_gate"].shape, (2, scale * scale, 8, 10))
            torch.testing.assert_close(
                details["weights"].sum(dim=1),
                torch.ones(2, scale * scale, 8, 10),
                atol=1e-4,
                rtol=1e-4,
            )
            self.assertLess(count_parameters(model), 1_000_000)

    def test_manual_task_modes_switch_coefficients(self) -> None:
        lr = torch.rand(1, 3, 8, 8)

        sr_only_model = self._build_model(scale=2, task_mode="sr_only")
        _, sr_only = sr_only_model(lr, return_details=True)
        self.assertGreater(float(sr_only["task_coefficients"][0, 0]), 0.0)
        self.assertEqual(float(sr_only["task_coefficients"][0, 1]), 0.0)
        self.assertEqual(float(sr_only["task_coefficients"][0, 2]), 0.0)

        sharp_model = self._build_model(scale=2, task_mode="sr_sharpen")
        _, sharp = sharp_model(lr, return_details=True)
        self.assertGreater(float(sharp["task_coefficients"][0, 1]), 0.0)
        self.assertEqual(float(sharp["task_coefficients"][0, 2]), 0.0)

        denoise_model = self._build_model(scale=2, task_mode="sr_denoise")
        _, denoise = denoise_model(lr, return_details=True)
        self.assertEqual(float(denoise["task_coefficients"][0, 1]), 0.0)
        self.assertGreater(float(denoise["task_coefficients"][0, 2]), 0.0)

    def test_gradients_flow_in_modular_hybrid_mode(self) -> None:
        model = self._build_model(scale=4, ablation_mode="hybrid_router", task_mode="sr_sharpen_denoise")
        model.train()
        lr = torch.rand(1, 3, 8, 8, requires_grad=True)
        output = model(lr)
        loss = output.mean()
        loss.backward()

        self.assertIsNotNone(lr.grad)
        self.assertGreater(float(lr.grad.abs().sum()), 0.0)
        parameter_grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        self.assertTrue(any(grad is not None and float(grad.abs().sum()) > 0.0 for grad in parameter_grads))

    def test_all_ablation_modes_forward(self) -> None:
        lr = torch.rand(1, 3, 8, 8)
        for ablation_mode in ("bicubic_only", "weight_predictor", "env_adapter", "hybrid_router"):
            model = self._build_model(scale=2, ablation_mode=ablation_mode)
            model.eval()
            output, details = model(lr, return_details=True)
            self.assertEqual(output.shape, (1, 3, 16, 16))
            self.assertEqual(details["ablation_mode"], ablation_mode)

    def test_basis_directional_head_forward(self) -> None:
        model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "basis_directional",
                "num_kernel_bases": 8,
                "directional_prior_strength": 0.6,
                "directional_fusion_mode": "residual",
                "directional_residual_strength": 0.5,
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
            }
        )
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 32, 32))
        self.assertEqual(details["weights"].shape, (1, 16, 16, 8, 8))
        self.assertEqual(details["directional_fusion_mode"], "residual")

    def test_basis_directional_model_can_remap_basis_checkpoint(self) -> None:
        basis_model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "basis",
                "num_kernel_bases": 12,
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
            }
        )
        directional_model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "basis_directional",
                "num_kernel_bases": 12,
                "directional_prior_strength": 0.45,
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "basis_to_directional.pth"
            save_checkpoint({"model": basis_model.state_dict()}, checkpoint_path)
            checkpoint = load_checkpoint(directional_model, checkpoint_path, strict=False)
        self.assertIn("sr_head.basis_coeff_head.weight", checkpoint.get("loaded_keys", []))
        self.assertIn("sr_head.basis_coeff_head.bias", checkpoint.get("loaded_keys", []))

    def test_basis_directional_residual_fusion_changes_kernel_response(self) -> None:
        torch.manual_seed(7)
        blend_head = BasisDirectionalWeightHead(
            feat_channels=12,
            weight_channels=16 * 4,
            num_bases=6,
            residual_scale=0.1,
            cond_dim=None,
            directional_prior_strength=0.6,
            directional_fusion_mode="blend",
            directional_residual_strength=0.5,
        )
        residual_head = BasisDirectionalWeightHead(
            feat_channels=12,
            weight_channels=16 * 4,
            num_bases=6,
            residual_scale=0.1,
            cond_dim=None,
            directional_prior_strength=0.6,
            directional_fusion_mode="residual",
            directional_residual_strength=0.5,
        )
        residual_head.load_state_dict(blend_head.state_dict())

        for head in (blend_head, residual_head):
            head.dir_coeff_head.weight.data.zero_()
            head.dir_coeff_head.bias.data.fill_(1.5)
            head.direction_mix_head[0].weight.data.zero_()
            head.direction_mix_head[0].bias.data.fill_(6.0)

        features = torch.rand(1, 12, 6, 6)
        guidance = torch.rand(1, 3, 6, 6)
        _, blend_residual = blend_head(features, guidance=guidance, scale=2)
        _, residual_residual = residual_head(features, guidance=guidance, scale=2)

        self.assertEqual(blend_residual.shape, residual_residual.shape)
        delta = (blend_residual - residual_residual).abs().sum().detach()
        self.assertGreater(float(delta), 1e-5)

    def test_progressive_model_supports_x4(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveKernelSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 10,
            }
        )
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 32, 32))
        self.assertTrue(details["progressive"])
        self.assertIn("stage1_details", details)
        self.assertIn("stage2_details", details)

    def test_progressive_model_backward_is_finite(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveKernelSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 10,
            }
        )
        model.train()
        lr = torch.rand(1, 3, 8, 8, requires_grad=True)
        output = model(lr)
        loss = output.mean()
        loss.backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(lr.grad).all())


class StageTrainingTests(unittest.TestCase):
    def test_apply_train_stage_config_merges_stage_settings(self) -> None:
        config = {
            "experiment_name": "demo",
            "model": {"default_task_mode": "auto", "sharpen_strength": 0.35},
            "train": {
                "epochs": 100,
                "lr": 2e-4,
                "stage_plan": {
                    "sharpen": {
                        "experiment_suffix": "stage_sharpen",
                        "model": {"default_task_mode": "sr_sharpen", "sharpen_strength": 0.5},
                        "train": {"epochs": 20, "lr": 1e-4},
                        "trainable_modules": ["sharpen_head"],
                    }
                },
            },
        }
        updated, stage_cfg = apply_train_stage_config(config, "sharpen")
        self.assertIsNotNone(stage_cfg)
        self.assertEqual(updated["experiment_name"], "demo_stage_sharpen")
        self.assertEqual(updated["model"]["default_task_mode"], "sr_sharpen")
        self.assertEqual(updated["model"]["sharpen_strength"], 0.5)
        self.assertEqual(updated["train"]["epochs"], 20)
        self.assertEqual(updated["train"]["lr"], 1e-4)
        self.assertEqual(updated["train"]["active_stage"], "sharpen")

    def test_sharpen_stage_can_resume_from_sr_weight_predictor_setup(self) -> None:
        config = {
            "experiment_name": "demo",
            "model": {
                "ablation_mode": "hybrid_router",
                "default_task_mode": "auto",
                "env_strength": 0.25,
            },
            "train": {
                "stage_plan": {
                    "sharpen": {
                        "model": {
                            "ablation_mode": "weight_predictor",
                            "default_task_mode": "sr_sharpen",
                            "env_strength": 0.0,
                        },
                        "train": {
                            "resume_strict": False,
                            "resume_optimizer": False,
                            "resume_reset_epoch": True,
                            "resume_reset_best": True,
                        },
                        "trainable_modules": ["sharpen_head"],
                    }
                }
            },
        }
        updated, stage_cfg = apply_train_stage_config(config, "sharpen")
        self.assertIsNotNone(stage_cfg)
        self.assertEqual(updated["model"]["ablation_mode"], "weight_predictor")
        self.assertEqual(updated["model"]["default_task_mode"], "sr_sharpen")
        self.assertEqual(updated["model"]["env_strength"], 0.0)
        self.assertFalse(updated["train"]["resume_strict"])
        self.assertFalse(updated["train"]["resume_optimizer"])
        self.assertTrue(updated["train"]["resume_reset_epoch"])
        self.assertTrue(updated["train"]["resume_reset_best"])
        self.assertEqual(stage_cfg["trainable_modules"], ["sharpen_head"])

    def test_distillation_stage_merges_teacher_settings(self) -> None:
        config = {
            "experiment_name": "demo",
            "model": {"default_task_mode": "sr_only"},
            "train": {
                "stage_plan": {
                    "distill": {
                        "experiment_suffix": "stage_distill",
                        "train": {
                            "distillation": {
                                "enabled": True,
                                "teacher_checkpoint": "/tmp/teacher.pth",
                                "image_weight": 0.2,
                            }
                        },
                        "trainable_modules": ["head", "sr_head"],
                    }
                }
            },
        }
        updated, stage_cfg = apply_train_stage_config(config, "distill")
        self.assertIsNotNone(stage_cfg)
        self.assertEqual(updated["experiment_name"], "demo_stage_distill")
        self.assertTrue(updated["train"]["distillation"]["enabled"])
        self.assertEqual(updated["train"]["distillation"]["teacher_checkpoint"], "/tmp/teacher.pth")
        self.assertEqual(updated["train"]["distillation"]["image_weight"], 0.2)

    def test_configure_model_trainable_modules_freezes_non_stage_modules(self) -> None:
        model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 2,
                "ablation_mode": "hybrid_router",
            }
        )
        enabled, missing = configure_model_trainable_modules(model, ["sharpen_head", "environment_encoder"])
        self.assertEqual(enabled, ["sharpen_head", "environment_encoder"])
        self.assertEqual(missing, [])
        sharpen_params = [parameter.requires_grad for parameter in model.sharpen_head.parameters()]
        self.assertTrue(all(sharpen_params))
        sr_params = [parameter.requires_grad for parameter in model.sr_head.parameters()]
        self.assertTrue(not any(sr_params))

    def test_configure_model_trainable_modules_supports_nested_progressive_paths(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveAdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "share_stage_weights": False,
            }
        )
        enabled, missing = configure_model_trainable_modules(
            model,
            ["stage2_model.head", "stage2_model.body_tail", "stage2_model.asrf_head", "stage_adapter"],
        )
        self.assertEqual(enabled, ["stage2_model.head", "stage2_model.body_tail", "stage2_model.asrf_head", "stage_adapter"])
        self.assertEqual(missing, [])
        self.assertTrue(all(parameter.requires_grad for parameter in model.stage2_model.head.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.stage2_model.body_tail.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.stage2_model.asrf_head.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.stage_adapter.parameters()))
        self.assertTrue(not any(parameter.requires_grad for parameter in model.stage1_model.parameters()))
        self.assertTrue(not any(parameter.requires_grad for parameter in model.stage2_model.body.parameters()))

    def test_partial_checkpoint_load_supports_x2_to_x4_transfer(self) -> None:
        x2_model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 2,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 12,
            }
        )
        x4_model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 12,
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "x2_transfer.pth"
            save_checkpoint({"model": x2_model.state_dict()}, checkpoint_path)
            checkpoint = load_checkpoint(x4_model, checkpoint_path, strict=False)
        self.assertGreater(len(checkpoint.get("loaded_keys", [])), 0)
        self.assertGreater(len(checkpoint.get("skipped_keys", [])), 0)

    def test_progressive_model_can_load_x2_checkpoint(self) -> None:
        x2_model = build_model(
            {
                "name": "TunnelAdaptiveSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 2,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 10,
            }
        )
        progressive_model = build_model(
            {
                "name": "ProgressiveKernelSRNet",
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "weight_head_type": "directional_separable",
                "num_kernel_bases": 10,
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "x2_to_progressive.pth"
            save_checkpoint({"model": x2_model.state_dict()}, checkpoint_path)
            checkpoint = load_checkpoint(progressive_model, checkpoint_path, strict=False)
        self.assertGreater(len(checkpoint.get("loaded_keys", [])), 0)


class ASRFModelTests(unittest.TestCase):
    @staticmethod
    def _build_model(scale: int, ablation_mode: str = "hybrid_router", task_mode: str = "auto") -> torch.nn.Module:
        return build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": scale,
                "ablation_mode": ablation_mode,
                "default_task_mode": task_mode,
                "enable_sharpen_head": True,
                "enable_denoise_head": True,
                "sr_strength": 1.0,
                "sharpen_strength": 0.35,
                "denoise_strength": 0.35,
                "env_strength": 0.25,
                "backbone_type": "distillation",
                "distillation_rate": 0.5,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "max_sparse_offset": 0.75,
                "base_support_scale": 1.1,
            }
        )

    def test_asrf_model_supports_x2_and_x4(self) -> None:
        for scale in (2, 4):
            model = self._build_model(scale=scale, ablation_mode="hybrid_router")
            model.eval()
            lr = torch.rand(2, 3, 8, 10)
            output, details = model(lr, return_details=True)

            self.assertEqual(output.shape, (2, 3, 8 * scale, 10 * scale))
            self.assertEqual(details["weights"].shape, (2, 8, scale * scale, 8, 10))
            self.assertEqual(details["sample_offsets"].shape, (2, scale * scale, 8, 2, 8, 10))
            self.assertEqual(details["expert_gates"].shape, (2, scale * scale, 4, 8, 10))
            self.assertEqual(details["support_scale"].shape, (2, scale * scale, 1, 8, 10))
            self.assertEqual(details["blend_map"].shape, (2, scale * scale, 8, 10))
            torch.testing.assert_close(
                details["weights"].sum(dim=1),
                torch.ones(2, scale * scale, 8, 10),
                atol=1e-4,
                rtol=1e-4,
            )
            torch.testing.assert_close(
                details["expert_gates"].sum(dim=2),
                torch.ones(2, scale * scale, 8, 10),
                atol=1e-4,
                rtol=1e-4,
            )
            self.assertLess(count_parameters(model), 1_000_000)

    def test_asrf_gradients_flow(self) -> None:
        model = self._build_model(scale=4, ablation_mode="hybrid_router", task_mode="sr_sharpen_denoise")
        model.train()
        lr = torch.rand(1, 3, 8, 8, requires_grad=True)
        output = model(lr)
        loss = output.mean()
        loss.backward()

        self.assertIsNotNone(lr.grad)
        self.assertGreater(float(lr.grad.abs().sum()), 0.0)
        parameter_grads = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        self.assertTrue(any(grad is not None and float(grad.abs().sum()) > 0.0 for grad in parameter_grads))

    def test_asrf_bicubic_only_mode_matches_fixed_branch_shape(self) -> None:
        model = self._build_model(scale=2, ablation_mode="bicubic_only")
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 16, 16))
        self.assertEqual(details["active_mode"], "fixed_bicubic")
        self.assertIsNone(details["sample_offsets"])

    def test_asrf_supports_optional_fifth_structure_expert(self) -> None:
        model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 5,
                "max_sparse_offset": 0.85,
                "base_support_scale": 1.15,
                "expert_temperature": 0.85,
                "texture_expert_boost": 0.25,
                "line_expert_boost": 0.40,
                "structure_gate_boost": 0.15,
            }
        )
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 32, 32))
        self.assertEqual(details["expert_gates"].shape, (1, 16, 5, 8, 8))
        self.assertEqual(details["structure_focus"].shape, (1, 1, 8, 8))
        torch.testing.assert_close(
            details["expert_gates"].sum(dim=2),
            torch.ones(1, 16, 8, 8),
            atol=1e-4,
            rtol=1e-4,
        )

    def test_asrf_stage_context_sanitizes_extreme_values(self) -> None:
        model = self._build_model(scale=2, ablation_mode="weight_predictor", task_mode="sr_only")
        stage_context = {
            "offset_gain": torch.tensor([[float("inf")]], dtype=torch.float32),
            "support_bias": torch.tensor([[float("nan")]], dtype=torch.float32),
            "anisotropy_bias": torch.tensor([[float("-inf")]], dtype=torch.float32),
            "direction_gain": torch.tensor([[1e6]], dtype=torch.float32),
            "sparse_gate_bias": torch.tensor([[float("inf")]], dtype=torch.float32),
            "expert_logit_bias": torch.full((1, 4), 1e6, dtype=torch.float32),
            "offset_limit": torch.tensor([[0.75]], dtype=torch.float32),
        }
        output, details = model(torch.rand(1, 3, 8, 8), stage_context=stage_context, return_details=True)
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(details["sample_offsets"]).all())
        self.assertTrue(torch.isfinite(details["weights"]).all())
        self.assertTrue(torch.isfinite(details["expert_gates"]).all())
        self.assertLessEqual(float(details["sample_offsets"].detach().abs().max()), 0.75 + 1e-5)

    def test_asrf_supports_lightweight_structure_adapter(self) -> None:
        model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "enable_structure_adapter": True,
                "structure_adapter_hidden_dim": 16,
                "structure_adapter_expert_scale": 0.12,
                "structure_adapter_gate_scale": 0.08,
                "structure_adapter_weight_scale": 0.05,
            }
        )
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 32, 32))
        self.assertTrue(details["structure_adapter_enabled"])
        self.assertEqual(details["structure_adapter_expert_residual"].shape, (1, 16, 4, 8, 8))
        self.assertEqual(details["structure_adapter_weight_residual"].shape, (1, 16, 8, 8, 8))
        self.assertEqual(details["structure_adapter_gate_residual"].shape, (1, 16, 8, 8))
        self.assertTrue(torch.isfinite(details["structure_adapter_expert_residual"]).all())
        self.assertTrue(torch.isfinite(details["structure_adapter_weight_residual"]).all())
        self.assertTrue(torch.isfinite(details["structure_adapter_gate_residual"]).all())

    def test_asrf_supports_residual_refiner(self) -> None:
        model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "enable_residual_refiner": True,
                "residual_refiner_hidden_dim": 16,
                "residual_refiner_expert_scale": 0.16,
                "residual_refiner_gate_scale": 0.08,
                "residual_refiner_weight_scale": 0.08,
                "residual_refiner_offset_scale": 0.05,
                "residual_refiner_mix_scale": 0.20,
            }
        )
        output, details = model(torch.rand(2, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (2, 3, 32, 32))
        self.assertTrue(details["residual_refiner_enabled"])
        self.assertEqual(details["residual_refiner_expert_residual"].shape, (2, 16, 4, 8, 8))
        self.assertEqual(details["residual_refiner_weight_residual"].shape, (2, 16, 8, 8, 8))
        self.assertEqual(details["residual_refiner_offset_residual"].shape, (2, 16, 8, 2, 8, 8))
        self.assertEqual(details["residual_refiner_gate_residual"].shape, (2, 16, 8, 8))
        self.assertEqual(details["residual_mix_hr"].shape, (2, 1, 32, 32))
        self.assertEqual(details["residual_adaptive_weights"].shape, (2, 8, 16, 8, 8))
        self.assertTrue(torch.isfinite(details["residual_mix_hr"]).all())

    def test_progressive_asrf_supports_x4_and_exposes_stage_details(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveAdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 5,
                "share_stage_weights": False,
            }
        )
        output, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        self.assertEqual(output.shape, (1, 3, 32, 32))
        self.assertTrue(details["progressive"])
        self.assertEqual(details["stage1_prediction"].shape, (1, 3, 16, 16))
        self.assertIn("stage1_details", details)
        self.assertIn("stage2_details", details)
        self.assertIn("stage1_context", details)
        self.assertIn("stage2_context", details)
        self.assertEqual(details["expert_gates"].shape, (1, 4, 5, 16, 16))

    def test_progressive_asrf_stage_adapter_can_separate_stage_contexts(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveAdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "share_stage_weights": True,
                "enable_stage_adapters": True,
                "stage_adapter_dim": 8,
            }
        )
        with torch.no_grad():
            model.stage_adapter.embedding.weight.zero_()
            model.stage_adapter.embedding.weight[1, 0] = 1.0
            model.stage_adapter.proj.weight.zero_()
            model.stage_adapter.proj.bias.zero_()
            model.stage_adapter.proj.weight[0, 0] = 1.0
            model.stage_adapter.proj.weight[1, 0] = 1.0
            model.stage_adapter.proj.weight[5, 0] = 1.0

        _, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        stage1_context = details["stage1_context"]
        stage2_context = details["stage2_context"]
        self.assertIsInstance(stage1_context, dict)
        self.assertIsInstance(stage2_context, dict)
        torch.testing.assert_close(stage1_context["offset_gain"], torch.ones_like(stage1_context["offset_gain"]))
        self.assertNotEqual(float(stage2_context["offset_gain"].item()), float(stage1_context["offset_gain"].item()))
        self.assertGreater(float(stage2_context["support_bias"].abs().item()), 0.0)
        self.assertGreater(float(stage2_context["expert_logit_bias"].abs().sum().item()), 0.0)

    def test_progressive_asrf_stage2_default_context_is_conservative(self) -> None:
        model = build_model(
            {
                "name": "ProgressiveAdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "share_stage_weights": False,
                "enable_stage_adapters": True,
                "stage_adapter_dim": 8,
            }
        )
        _, details = model(torch.rand(1, 3, 8, 8), return_details=True)
        stage1_context = details["stage1_context"]
        stage2_context = details["stage2_context"]
        self.assertGreaterEqual(float(stage1_context["offset_gain"].item()), 0.99)
        self.assertLess(float(stage2_context["offset_gain"].item()), float(stage1_context["offset_gain"].item()))
        self.assertLess(float(stage2_context["support_bias"].item()), 0.0)
        self.assertLess(float(stage2_context["sparse_gate_bias"].item()), 0.0)
        self.assertLess(float(stage2_context["offset_limit"].item()), float(stage1_context["offset_limit"].item()))

    def test_progressive_asrf_can_load_single_stage_checkpoint(self) -> None:
        single_stage = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 2,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
            }
        )
        progressive = build_model(
            {
                "name": "ProgressiveAdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "share_stage_weights": False,
            }
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "single_stage_asrf_to_progressive.pth"
            save_checkpoint({"model": single_stage.state_dict()}, checkpoint_path)
            checkpoint = load_checkpoint(progressive, checkpoint_path, strict=False)
        self.assertIn("stage1_model.asrf_head.body.0.weight", checkpoint.get("loaded_keys", []))
        self.assertIn("stage2_model.asrf_head.body.0.weight", checkpoint.get("loaded_keys", []))
        self.assertIn("stage1_model.asrf_head.offset_head.weight", checkpoint.get("loaded_keys", []))
        self.assertIn("stage2_model.asrf_head.offset_head.weight", checkpoint.get("loaded_keys", []))


class CheckpointSoupTests(unittest.TestCase):
    def test_make_compatible_checkpoint_state_preserves_current_values_for_missing_keys(self) -> None:
        base_model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
            }
        )
        adapter_model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "enable_structure_adapter": True,
                "structure_adapter_hidden_dim": 16,
                "structure_adapter_expert_scale": 0.12,
                "structure_adapter_gate_scale": 0.08,
                "structure_adapter_weight_scale": 0.05,
            }
        )
        current_state = adapter_model.state_dict()
        compatible_state, loaded_keys, skipped_keys, _ = make_compatible_checkpoint_state(
            adapter_model,
            {"model": base_model.state_dict()},
        )
        self.assertIn("structure_adapter.feature_proj.weight", skipped_keys)
        self.assertNotIn("structure_adapter.feature_proj.weight", loaded_keys)
        torch.testing.assert_close(
            compatible_state["structure_adapter.feature_proj.weight"],
            current_state["structure_adapter.feature_proj.weight"],
        )

    def test_make_compatible_checkpoint_state_preserves_current_values_for_missing_refiner_keys(self) -> None:
        base_model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
            }
        )
        refined_model = build_model(
            {
                "name": "AdaptiveSparseKernelSRNet",
                "in_channels": 3,
                "out_channels": 3,
                "feat_channels": 24,
                "cond_dim": 16,
                "num_blocks": 4,
                "upscale": 4,
                "ablation_mode": "weight_predictor",
                "default_task_mode": "sr_only",
                "enable_sharpen_head": False,
                "enable_denoise_head": False,
                "num_support_points": 8,
                "num_sparse_experts": 4,
                "enable_residual_refiner": True,
                "residual_refiner_hidden_dim": 16,
                "residual_refiner_expert_scale": 0.16,
                "residual_refiner_gate_scale": 0.08,
                "residual_refiner_weight_scale": 0.08,
                "residual_refiner_offset_scale": 0.05,
                "residual_refiner_mix_scale": 0.20,
            }
        )
        current_state = refined_model.state_dict()
        compatible_state, loaded_keys, skipped_keys, _ = make_compatible_checkpoint_state(
            refined_model,
            {"model": base_model.state_dict()},
        )
        self.assertIn("residual_refiner.feature_proj.weight", skipped_keys)
        self.assertNotIn("residual_refiner.feature_proj.weight", loaded_keys)
        torch.testing.assert_close(
            compatible_state["residual_refiner.feature_proj.weight"],
            current_state["residual_refiner.feature_proj.weight"],
        )

    def test_blend_compatible_states_averages_floating_parameters(self) -> None:
        state_a = {
            "weight": torch.tensor([1.0, 3.0], dtype=torch.float32),
            "counter": torch.tensor([2], dtype=torch.int64),
        }
        state_b = {
            "weight": torch.tensor([5.0, 7.0], dtype=torch.float32),
            "counter": torch.tensor([9], dtype=torch.int64),
        }
        blended = blend_compatible_states([state_a, state_b], weights=[0.25, 0.75])
        torch.testing.assert_close(blended["weight"], torch.tensor([4.0, 6.0], dtype=torch.float32))
        self.assertEqual(int(blended["counter"].item()), 2)


if __name__ == "__main__":
    unittest.main()
