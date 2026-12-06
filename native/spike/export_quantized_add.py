# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "executorch==1.6.0",
# ]
# ///
"""Export a tiny INT8 QDQ .pte fixture exercising quantized_decomposed::* ops.

The graph intentionally runs without XNNPACK delegation so that quantize_per_tensor.out and
dequantize_per_tensor.out execute on quantized_ops_lib CPU kernels. Without quantized_ops_lib
linked, loading this .pte fails with MissingOperator.

Run:
    uv run --python 3.12 native/spike/export_quantized_add.py
"""
from pathlib import Path
import torch
from torch.export import export
from executorch.exir import to_edge
import executorch.kernels.quantized  # noqa: F401 - registers .out variants for quantized_decomposed ops


class QuantizedAdd(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        scale = 0.25
        zero_point = 0
        qmin = -128
        qmax = 127
        qa = torch.ops.quantized_decomposed.quantize_per_tensor(
            a, scale, zero_point, qmin, qmax, torch.int8
        )
        da = torch.ops.quantized_decomposed.dequantize_per_tensor(
            qa, scale, zero_point, qmin, qmax, torch.int8
        )
        qb = torch.ops.quantized_decomposed.quantize_per_tensor(
            b, scale, zero_point, qmin, qmax, torch.int8
        )
        db = torch.ops.quantized_decomposed.dequantize_per_tensor(
            qb, scale, zero_point, qmin, qmax, torch.int8
        )
        s = da + db
        qs = torch.ops.quantized_decomposed.quantize_per_tensor(
            s, scale, zero_point, qmin, qmax, torch.int8
        )
        return torch.ops.quantized_decomposed.dequantize_per_tensor(
            qs, scale, zero_point, qmin, qmax, torch.int8
        )


def main() -> None:
    model = QuantizedAdd().eval()
    example = (torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.tensor([0.5, 1.5, 2.5, 3.5]))
    exported = export(model, example)
    et_prog = to_edge(exported).to_executorch()
    out_path = Path(__file__).resolve().parent / "quantized_add.pte"
    out_path.write_bytes(et_prog.buffer)
    ops = [op.name for op in et_prog.executorch_program.execution_plan[0].operators]
    print(f"Wrote {out_path} ({len(et_prog.buffer)} bytes), ops={ops}")


if __name__ == "__main__":
    main()
