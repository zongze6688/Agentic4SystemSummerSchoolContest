from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryBlock:
    offset: int
    size: int
    free: bool = False


class DeviceMemoryPool:
    def __init__(self):
        self.blocks: list[MemoryBlock] = []
        self.next_offset = 0

    def malloc(self, size: int) -> MemoryBlock:
        candidates = [block for block in self.blocks if block.free and block.size >= size]
        if candidates:
            block = min(candidates, key=lambda item: item.size)
            block.free = False
            return block
        block = MemoryBlock(self.next_offset, size)
        self.next_offset += size
        self.blocks.append(block)
        return block

    def free(self, block: MemoryBlock) -> None:
        block.free = True
        self._coalesce()

    def _coalesce(self) -> None:
        self.blocks.sort(key=lambda item: item.offset)
        merged: list[MemoryBlock] = []
        for block in self.blocks:
            if merged and merged[-1].free and block.free and merged[-1].offset + merged[-1].size == block.offset:
                merged[-1].size += block.size
            else:
                merged.append(block)
        self.blocks = merged


@dataclass
class PlanStep:
    kind: str
    name: str
    stream: str
    deps: list[str] = field(default_factory=list)
    buffer: int | None = None


def analyze_lifetimes(nodes: list[Any]) -> dict[str, tuple[int, int]]:
    uses: dict[str, list[int]] = {}
    for index, node in enumerate(nodes):
        for tensor in getattr(node, "inputs", node.get("inputs", [])):
            uses.setdefault(tensor, []).append(index)
        for tensor in getattr(node, "outputs", node.get("outputs", [])):
            uses.setdefault(tensor, []).append(index)
    return {tensor: (min(points), max(points)) for tensor, points in uses.items()}


def build_execution_plan(graph: Any, tensor_sizes: dict[str, int] | None = None) -> list[PlanStep]:
    tensor_sizes = tensor_sizes or {}
    pool = DeviceMemoryPool()
    lifetimes = analyze_lifetimes(graph.nodes)
    active: dict[str, MemoryBlock] = {}
    plan: list[PlanStep] = []

    for input_record in graph.inputs:
        name = input_record["name"]
        block = pool.malloc(tensor_sizes.get(name, 4096))
        active[name] = block
        plan.append(PlanStep("h2d", name, "copy0", buffer=block.offset))

    for index, node in enumerate(graph.nodes):
        for tensor in getattr(node, "inputs", []):
            lifetime = lifetimes.get(tensor)
            if lifetime and lifetime[1] < index and tensor in active:
                pool.free(active.pop(tensor))
        for tensor in getattr(node, "outputs", []):
            block = pool.malloc(tensor_sizes.get(tensor, 4096))
            active[tensor] = block
        if index + 1 < len(graph.nodes):
            next_node = graph.nodes[index + 1]
            for tensor in getattr(next_node, "inputs", []):
                if tensor not in active and "." in tensor:
                    block = pool.malloc(tensor_sizes.get(tensor, 4096))
                    active[tensor] = block
                    plan.append(PlanStep("prefetch_weight", tensor, "copy1", deps=[node.name], buffer=block.offset))
        stream = f"compute{index % 2}"
        plan.append(PlanStep("kernel", node.name, stream, deps=list(getattr(node, "inputs", []))))
    return plan
