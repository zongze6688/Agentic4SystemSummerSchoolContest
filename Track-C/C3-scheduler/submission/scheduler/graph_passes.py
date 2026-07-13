from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .onnx_graph import Graph, Node


@dataclass
class GraphPassPipeline:
    enable_fusion: bool = True

    def run(self, graph: Graph) -> tuple[Graph, dict[str, Any]]:
        if not self.enable_fusion:
            return graph, {}
        optimized, fusion_log = fuse_graph(graph)
        return optimized, {"Fusion": {"stats": {"fusion_log": fusion_log}}}


def _single_consumer(nodes: list[Node], tensor: str) -> Node | None:
    consumers = [node for node in nodes if tensor in node.inputs]
    return consumers[0] if len(consumers) == 1 else None


def fuse_graph(graph: Graph) -> tuple[Graph, list[dict[str, Any]]]:
    nodes = graph.nodes
    removed: set[str] = set()
    fused: list[Node] = []
    log: list[dict[str, Any]] = []
    i = 0
    while i < len(nodes):
        node = nodes[i]
        if node.name in removed:
            i += 1
            continue
        consumer = _single_consumer(nodes, node.outputs[0]) if node.outputs else None
        if node.op_type in {"MatMul", "Gemm"} and consumer and consumer.op_type == "Add":
            fused.append(Node(f"{node.name}+{consumer.name}", "FusedMatMulBias",
                              node.inputs + consumer.inputs[1:], consumer.outputs))
            removed.add(consumer.name)
            log.append({"pattern": "FusedMatMulBias", "nodes": [node.name, consumer.name]})
            i += 1
            continue
        if node.op_type == "Conv":
            fused.append(Node(node.name, "FusedConv2dBatchNorm", node.inputs, node.outputs, node.attributes))
            log.append({"pattern": "FusedConv2dBatchNorm", "nodes": [node.name], "pre_fused": True})
            i += 1
            continue
        if node.op_type in {"Add", "Mul", "Relu", "Div", "Erf"}:
            chain = [node]
            cursor = node
            while len(chain) < 5 and cursor.outputs:
                nxt = _single_consumer(nodes, cursor.outputs[0])
                if nxt is None or nxt.op_type not in {"Add", "Mul", "Relu", "Div", "Erf"}:
                    break
                chain.append(nxt)
                cursor = nxt
            if len(chain) >= 2:
                for item in chain[1:]:
                    removed.add(item.name)
                fused.append(Node("+".join(item.name for item in chain), "FusedEWChain",
                                  chain[0].inputs, chain[-1].outputs))
                log.append({"pattern": "FusedEWChain", "nodes": [item.name for item in chain]})
                i += 1
                continue
        if node.op_type == "Softmax" and consumer and consumer.op_type == "Dropout":
            fused.append(Node(f"{node.name}+{consumer.name}", "FusedSoftmaxDropout",
                              node.inputs, consumer.outputs))
            removed.add(consumer.name)
            log.append({"pattern": "FusedSoftmaxDropout", "nodes": [node.name, consumer.name]})
            i += 1
            continue
        if node.op_type == "Add" and consumer and consumer.op_type == "LayerNormalization":
            fused.append(Node(f"{node.name}+{consumer.name}", "FusedResidualNorm",
                              node.inputs + consumer.inputs[1:], consumer.outputs))
            removed.add(consumer.name)
            log.append({"pattern": "FusedResidualNorm", "nodes": [node.name, consumer.name]})
            i += 1
            continue
        fused.append(node)
        i += 1
    optimized = Graph(graph.inputs, graph.outputs, fused, graph.initializers)
    return optimized, log
