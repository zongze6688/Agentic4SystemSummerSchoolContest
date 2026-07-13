from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto


def _dtype_name(elem_type: int) -> str:
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN_{elem_type}"


def _shape(value_info: Any) -> list[Any]:
    dims = []
    tensor_type = value_info.type.tensor_type
    for dim in tensor_type.shape.dim:
        if dim.dim_param:
            dims.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        else:
            dims.append(None)
    return dims


def _value_record(value_info: Any) -> dict[str, Any]:
    tensor_type = value_info.type.tensor_type
    return {
        "name": value_info.name,
        "dtype": _dtype_name(tensor_type.elem_type),
        "shape": _shape(value_info),
    }


@dataclass
class Node:
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    nodes: list[Node]
    initializers: set[str] = field(default_factory=set)

    def to_json(self) -> dict[str, Any]:
        producer = {}
        for node in self.nodes:
            for tensor in node.outputs:
                producer[tensor] = node.name
        edges = []
        for node in self.nodes:
            for tensor in node.inputs:
                src = producer.get(tensor)
                if src is not None:
                    edges.append({"src_node": src, "dst_node": node.name, "tensor": tensor})
        return {
            "format_version": "1.0",
            "graph_inputs": self.inputs,
            "graph_outputs": self.outputs,
            "nodes": [
                {
                    "name": node.name,
                    "op_type": node.op_type,
                    "inputs": node.inputs,
                    "outputs": node.outputs,
                    "attributes": node.attributes,
                }
                for node in self.nodes
            ],
            "edges": edges,
        }

    def validate(self) -> bool:
        available = {item["name"] for item in self.inputs} | set(self.initializers)
        for node in self.nodes:
            for tensor in node.inputs:
                if tensor and tensor not in available:
                    return False
            available.update(node.outputs)
        return all(item["name"] in available for item in self.outputs)


def _attribute_value(attr: Any) -> Any:
    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, onnx.TensorProto):
        return {
            "tensor_name": value.name,
            "dtype": _dtype_name(value.data_type),
            "dims": list(value.dims),
        }
    if isinstance(value, onnx.GraphProto):
        return {"graph_name": value.name, "nodes": len(value.node)}
    if isinstance(value, tuple):
        return [
            {
                "tensor_name": item.name,
                "dtype": _dtype_name(item.data_type),
                "dims": list(item.dims),
            }
            if isinstance(item, onnx.TensorProto)
            else item
            for item in value
        ]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def import_onnx_graph(path: str | Path) -> Graph:
    model = onnx.load(str(path))
    graph = model.graph
    initializer_names = {init.name for init in graph.initializer}
    inputs = [_value_record(item) for item in graph.input if item.name not in initializer_names]
    outputs = [_value_record(item) for item in graph.output]
    nodes = []
    for index, node in enumerate(graph.node):
        name = node.name or f"{node.op_type}_{index}"
        nodes.append(
            Node(
                name=name,
                op_type=node.op_type,
                inputs=list(node.input),
                outputs=list(node.output),
                attributes={attr.name: _attribute_value(attr) for attr in node.attribute},
            )
        )
    return Graph(inputs=inputs, outputs=outputs, nodes=nodes, initializers=initializer_names)


def main_export(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    graph = import_onnx_graph(args.onnx)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(graph.to_json(), indent=2), encoding="utf-8")
    return 0
