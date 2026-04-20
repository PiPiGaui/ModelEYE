"""
Export fine-tuned SAM3 to OpenVINO IR format for Intel NPU inference.

Usage:
    python export_openvino.py --checkpoint outputs/checkpoints/best.pt \
                              --config config/train_local.yaml \
                              --output exports/sam3_npu
"""

import argparse
import os
import yaml
import torch


def export(checkpoint_path: str, cfg: dict, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    from sam3.model_builder import build_sam3_image_model
    model = build_sam3_image_model(variant=cfg["model"]["variant"])
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    image_size = cfg["data"]["image_size"]
    dummy_input = torch.randn(1, 3, image_size, image_size)

    # Step 1: Export to ONNX
    onnx_path = os.path.join(output_dir, "sam3.onnx")
    print(f"[1/2] Exporting ONNX → {onnx_path}")
    torch.onnx.export(
        model.image_encoder,
        dummy_input,
        onnx_path,
        input_names=["image"],
        output_names=["features"],
        dynamic_axes={"image": {0: "batch"}, "features": {0: "batch"}},
        opset_version=17,
    )

    # Step 2: Convert to OpenVINO IR
    print(f"[2/2] Converting to OpenVINO IR...")
    try:
        import openvino as ov
        core = ov.Core()
        ov_model = ov.convert_model(onnx_path)
        ir_path = os.path.join(output_dir, "sam3_encoder.xml")
        ov.save_model(ov_model, ir_path)
        print(f"  OpenVINO IR saved → {ir_path}")

        devices = core.available_devices
        print(f"  Available devices: {devices}")
        if "NPU" in devices:
            print("  ✓ Intel NPU detected — can run with device='NPU'")
        else:
            print("  ! NPU not found — will fall back to CPU/GPU")
    except ImportError:
        print("  openvino not installed. Install: pip install openvino")
        print(f"  ONNX saved at {onnx_path}, convert manually with 'ovc' tool")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/train_local.yaml")
    parser.add_argument("--output", type=str, default="exports/sam3_npu")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    export(args.checkpoint, cfg, args.output)
