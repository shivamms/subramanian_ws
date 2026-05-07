#!/usr/bin/env python3
"""
Export YOLOv8n to ONNX (FP32) and produce an INT8 dynamically-quantized variant.
"""

from pathlib import Path

from ultralytics import YOLO
from onnxruntime.quantization import quantize_dynamic, QuantType


def main():
    out_dir = Path("/root/subramanian_ws/src/yolo_benchmark/models")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[export] loading yolov8n.pt")
    model = YOLO("yolov8n.pt")

    print("[export] exporting to ONNX FP32")
    fp32_path = model.export(
        format="onnx",
        imgsz=640,
        opset=12,
        simplify=True,
        dynamic=False,
    )
    fp32_path = Path(fp32_path)
    print(f"[export] FP32 ONNX written: {fp32_path}")

    fp32_target = out_dir / "yolov8n_fp32.onnx"
    fp32_path.rename(fp32_target)
    print(f"[export] moved to {fp32_target}")

    int8_target = out_dir / "yolov8n_int8.onnx"
    print(f"[export] dynamic INT8 quantization -> {int8_target}")
    quantize_dynamic(
        model_input=str(fp32_target),
        model_output=str(int8_target),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = fp32_target.stat().st_size / (1024 * 1024)
    int8_mb = int8_target.stat().st_size / (1024 * 1024)
    pt_path = Path("yolov8n.pt")
    pt_mb = pt_path.stat().st_size / (1024 * 1024) if pt_path.exists() else 0

    print(f"\n[export] === SIZE SUMMARY ===")
    print(f"  yolov8n.pt:        {pt_mb:6.2f} MB")
    print(f"  yolov8n_fp32.onnx: {fp32_mb:6.2f} MB")
    print(f"  yolov8n_int8.onnx: {int8_mb:6.2f} MB")
    if int8_mb > 0:
        print(f"  INT8 compression:  {fp32_mb/int8_mb:.2f}x")


if __name__ == "__main__":
    main()