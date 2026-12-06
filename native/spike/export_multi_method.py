# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "torch==2.15.0",
#   "executorch==1.6.0",
# ]
# ///
"""Export a tiny multi-method .pte fixture with two distinct methods: 'add_one' and 'weighted_sum'.

Intentionally omits 'forward' to exercise non-default method selection (methodName option),
secondary method loading/invocation on the same EtRuntime/EtModel, and share_memory_arenas=true.

Run:
    uv run --python 3.12 native/spike/export_multi_method.py
"""
from pathlib import Path
import torch
from torch.export import export
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner


class AddOne(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0


class WeightedSum(torch.nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * 2.0 + b * 3.0


def main() -> None:
    ep_add_one = export(AddOne().eval(), (torch.ones(4),))
    ep_weighted_sum = export(WeightedSum().eval(), (torch.ones(2), torch.ones(2)))

    et_prog = to_edge_transform_and_lower(
        {
            "add_one": ep_add_one,
            "weighted_sum": ep_weighted_sum,
        },
        partitioner=[XnnpackPartitioner()],
    ).to_executorch()

    out_path = Path(__file__).resolve().parent / "multi_method.pte"
    out_path.write_bytes(et_prog.buffer)
    methods = [plan.name for plan in et_prog.executorch_program.execution_plan]
    print(f"Wrote {out_path} ({len(et_prog.buffer)} bytes), methods={methods}")


if __name__ == "__main__":
    main()
