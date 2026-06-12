# src/inference/onnx_exporter.py
import torch
import onnx
from pathlib import Path

def export_to_onnx(
    model: torch.nn.Module,
    save_path: str,
    seq_len: int = 15,
    input_size: tuple = (3, 224, 224)
) -> None:
    """
    Export trained PyTorch model to ONNX format for TensorRT compilation.
    Uses dynamic batch axis so TensorRT engine supports batch sizes 1–8.
    """
    model.eval()
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, seq_len, *input_size).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        save_path,
        export_params=True,
        opset_version=17,                           # Most recent stable opset
        input_names=["sequence"],
        output_names=["class_logits"],
        dynamic_axes={
            "sequence":     {0: "batch_size"},      # Dynamic batch size
            "class_logits": {0: "batch_size"}
        },
        do_constant_folding=True,                   # Fold compile-time constants
        verbose=False
    )

    # Validate ONNX graph
    onnx_model = onnx.load(save_path)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX exported and validated: {save_path}")
    print(f"  Input:  {[n.name for n in onnx_model.graph.input]}")
    print(f"  Output: {[n.name for n in onnx_model.graph.output]}")
