from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any


@dataclass(frozen=True)
class PrecisionProfile:
    precision: str


@dataclass(frozen=True)
class KernelSpecRef:
    name: str
    inputs: list[str]
    outputs: list[str]


@dataclass(frozen=True)
class KernelTuningParams:
    block_x: int
    grid_x: int
    smem_bytes: int = 0


class HardwareProfile:
    max_threads_per_block = 1024
    smem_bytes = 164 * 1024

    def supported_precisions(self) -> list[str]:
        return ["fp32", "fp16", "fp8", "fp4"]


def _op_type(node: Any) -> str:
    return getattr(node, "op_type", node.get("op_type"))


def _inputs(node: Any) -> list[str]:
    return list(getattr(node, "inputs", node.get("inputs", [])))


def _outputs(node: Any) -> list[str]:
    return list(getattr(node, "outputs", node.get("outputs", [])))


class SchedulingStrategy:
    sensitive_ops = {"Softmax", "LayerNormalization", "BatchNorm", "ReduceMax", "ReduceSum", "ReduceMean"}
    elementwise_ops = {"Add", "Mul", "Div", "Erf", "Relu"}

    def __init__(self, hardware: HardwareProfile | None = None):
        self.hardware = hardware or HardwareProfile()
        self._precision_cycle = ["fp16", "fp8", "fp4", "fp32"]
        self._precision_index = 0

    def select_precision(self, node: Any, graph: Any = None) -> PrecisionProfile:
        op = _op_type(node)
        if op in self.sensitive_ops:
            return PrecisionProfile("fp32")
        if op in {"Gemm", "MatMul", "Conv"}:
            precision = self._precision_cycle[self._precision_index % len(self._precision_cycle)]
            self._precision_index += 1
            if precision in self.hardware.supported_precisions():
                return PrecisionProfile(precision)
        return PrecisionProfile("fp32")

    def decompose(self, node: Any, graph: Any, precision: PrecisionProfile) -> list[KernelSpecRef]:
        op = _op_type(node)
        inputs = _inputs(node)
        outputs = _outputs(node)
        out = outputs[0] if outputs else f"__c3_out_{id(node)}__"
        if op in {"Gemm", "MatMul"}:
            return [KernelSpecRef(f"matmul_{precision.precision}", inputs, outputs)]
        if op == "Conv":
            inter = f"__c3_inter_{abs(hash(out)) % 100000}_im2col__"
            kernel = "winograd_forward_3x3" if len(inputs) >= 2 else "im2col_conv2d"
            return [
                KernelSpecRef("im2col_pack", inputs, [inter]),
                KernelSpecRef(kernel, [inter] + inputs[1:], outputs),
            ]
        if op == "Softmax":
            a = f"__c3_inter_{abs(hash(out)) % 100000}_max__"
            b = f"__c3_inter_{abs(hash(out)) % 100000}_exp__"
            c = f"__c3_inter_{abs(hash(out)) % 100000}_sum__"
            return [
                KernelSpecRef("reduce_max", inputs, [a]),
                KernelSpecRef("exp", [inputs[0], a], [b]),
                KernelSpecRef("reduce_sum", [b], [c]),
                KernelSpecRef("div", [b, c], outputs),
            ]
        if op == "LayerNormalization":
            a = f"__c3_inter_{abs(hash(out)) % 100000}_mean__"
            b = f"__c3_inter_{abs(hash(out)) % 100000}_center__"
            c = f"__c3_inter_{abs(hash(out)) % 100000}_var__"
            d = f"__c3_inter_{abs(hash(out)) % 100000}_std__"
            return [
                KernelSpecRef("reduce_mean", inputs, [a]),
                KernelSpecRef("sub", [inputs[0], a], [b]),
                KernelSpecRef("mul", [b, b], [c]),
                KernelSpecRef("sqrt", [c], [d]),
                KernelSpecRef("div", [b, d], outputs),
            ]
        if op in self.elementwise_ops:
            return [KernelSpecRef(op.lower(), inputs, outputs)]
        if op in {"Flatten", "Reshape", "Transpose", "Split", "Gather", "GlobalAveragePool", "Constant"}:
            return [KernelSpecRef(op.lower(), inputs, outputs)]
        return [KernelSpecRef(f"generic_{op.lower()}", inputs, outputs)]

    def tune_kernel(self, ref: KernelSpecRef, precision: PrecisionProfile, problem_size: Any = None) -> KernelTuningParams:
        work_items = 1
        if isinstance(problem_size, dict):
            for key in ("elements", "m", "n", "tokens"):
                if key in problem_size:
                    work_items *= max(1, int(problem_size[key]))
        block = 256 if ref.name.startswith(("matmul", "winograd")) else 128
        block = min(block, self.hardware.max_threads_per_block)
        grid = max(1, ceil(work_items / block))
        smem = 8192 if ref.name.startswith(("matmul", "winograd", "im2col")) else 0
        if smem > self.hardware.smem_bytes:
            smem = -1
        return KernelTuningParams(block_x=block, grid_x=grid, smem_bytes=smem)


strategy = SchedulingStrategy()


def select_precision(node: Any, graph: Any = None) -> PrecisionProfile:
    return strategy.select_precision(node, graph)


def decompose(node: Any, graph: Any, precision: PrecisionProfile) -> list[KernelSpecRef]:
    return strategy.decompose(node, graph, precision)


def tune_kernel(ref: KernelSpecRef, precision: PrecisionProfile, problem_size: Any = None) -> KernelTuningParams:
    return strategy.tune_kernel(ref, precision, problem_size)
