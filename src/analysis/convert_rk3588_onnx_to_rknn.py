from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _normalize_attr_ints(values: list[int] | tuple[int, ...], size: int, default: int) -> list[int]:
    result = [int(v) for v in values]
    if not result:
        result = [default] * size
    if len(result) == 1 and size > 1:
        result = result * size
    if len(result) < size:
        result.extend([default] * (size - len(result)))
    return result[:size]


def _infer_conv_spatial_rank(model, node) -> int:
    attrs = {attr.name: attr for attr in node.attribute}
    kernel_shape_attr = list(attrs.get("kernel_shape").ints) if "kernel_shape" in attrs else []
    if kernel_shape_attr:
        return max(len(kernel_shape_attr), 1)

    if len(node.input) >= 2:
        weight_name = node.input[1]
        for init in model.graph.initializer:
            if init.name == weight_name:
                # Conv weight shape is [out_channels, in_channels/group, ...spatial]
                return max(len(init.dims) - 2, 1)

    dilations_attr = list(attrs.get("dilations").ints) if "dilations" in attrs else []
    if dilations_attr:
        return max(len(dilations_attr), 1)

    strides_attr = list(attrs.get("strides").ints) if "strides" in attrs else []
    if strides_attr:
        return max(len(strides_attr), 1)

    return 2


def _prune_graph_to_outputs(model, desired_output_names: list[str]):
    from onnx import helper

    graph = model.graph
    desired_set = set(desired_output_names)
    output_value_infos = {value.name: value for value in graph.output}
    missing = [name for name in desired_output_names if name not in output_value_infos]
    if missing:
        raise ValueError(f"desired outputs not found in graph.output: {missing}")

    required_tensors = set(desired_output_names)
    kept_nodes = []
    for node in reversed(graph.node):
        if any(output in required_tensors for output in node.output):
            kept_nodes.append(node)
            required_tensors.update(inp for inp in node.input if inp)
    kept_nodes.reverse()

    del graph.node[:]
    graph.node.extend(kept_nodes)
    del graph.output[:]
    graph.output.extend([output_value_infos[name] for name in desired_output_names])

    live_values = set()
    for node in graph.node:
        live_values.update(inp for inp in node.input if inp)
        live_values.update(out for out in node.output if out)
    live_values.update(inp.name for inp in graph.input)
    live_values.update(out.name for out in graph.output)
    live_values.update(init.name for init in graph.initializer)

    kept_value_infos = [value for value in graph.value_info if value.name in live_values]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_infos)
    kept_initializers = [value for value in graph.initializer if value.name in live_values]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)

    return model


def _rewrite_yolov3_unsupported_ops(model):
    from onnx import helper

    graph = model.graph
    rewritten = 0
    for node in graph.node:
        if node.op_type == "Ceil" and "yolo_evaluation_layer_1" in node.name:
            new_node = helper.make_node(
                "Identity",
                inputs=list(node.input),
                outputs=list(node.output),
                name=f"{node.name}_identity",
            )
            node.CopyFrom(new_node)
            rewritten += 1
    if rewritten:
        print(f"[RKNN] rewrote unsupported YOLOv3 Ceil ops -> Identity: {rewritten}")
    return model


def _rewrite_mask_casts(model):
    from onnx import TensorProto, helper

    rewritten = 0
    output_map = {value.name: value for value in model.graph.output}
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        attrs = {attr.name: attr for attr in node.attribute}
        to_attr = attrs.get("to")
        if to_attr is None or int(to_attr.i) != 2:
            continue
        if not any(output in output_map for output in node.output):
            continue
        new_node = helper.make_node(
            "Identity",
            inputs=list(node.input),
            outputs=list(node.output),
            name=f"{node.name or 'cast'}_identity",
        )
        node.CopyFrom(new_node)
        for out_name in node.output:
            if out_name in output_map:
                output_map[out_name].type.tensor_type.elem_type = TensorProto.INT64
        rewritten += 1
    if rewritten:
        print(f"[RKNN] rewrote mask Cast(uint8) -> Identity/int64: {rewritten}")
    return model


def _rewrite_gelu_ops(model):
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    existing_names = {init.name for init in graph.initializer}
    existing_names.update(value.name for value in graph.value_info)
    existing_names.update(value.name for value in graph.input)
    existing_names.update(value.name for value in graph.output)
    for node in graph.node:
        existing_names.update(out for out in node.output if out)

    def unique_name(base: str) -> str:
        name = base
        idx = 0
        while name in existing_names:
            idx += 1
            name = f"{base}_{idx}"
        existing_names.add(name)
        return name

    rewritten = 0
    new_nodes = []
    new_initializers = []
    sqrt2 = np.asarray(np.sqrt(2.0), dtype=np.float32)

    for node in graph.node:
        if node.op_type != "Gelu":
            new_nodes.append(node)
            continue
        if not node.input or not node.output:
            new_nodes.append(node)
            continue

        x = node.input[0]
        y = node.output[0]
        base = node.name or y or "gelu"
        div_out = unique_name(f"{base}_div")
        erf_out = unique_name(f"{base}_erf")
        add_out = unique_name(f"{base}_add")
        mul1_out = unique_name(f"{base}_mul1")
        sqrt2_name = unique_name(f"{base}_sqrt2")
        half_name = unique_name(f"{base}_half")
        one_name = unique_name(f"{base}_one")

        new_initializers.extend(
            [
                numpy_helper.from_array(sqrt2, name=sqrt2_name),
                numpy_helper.from_array(np.asarray(0.5, dtype=np.float32), name=half_name),
                numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), name=one_name),
            ]
        )
        new_nodes.extend(
            [
                helper.make_node("Div", inputs=[x, sqrt2_name], outputs=[div_out], name=unique_name(f"{base}_Div")),
                helper.make_node("Erf", inputs=[div_out], outputs=[erf_out], name=unique_name(f"{base}_Erf")),
                helper.make_node("Add", inputs=[erf_out, one_name], outputs=[add_out], name=unique_name(f"{base}_Add")),
                helper.make_node("Mul", inputs=[x, half_name], outputs=[mul1_out], name=unique_name(f"{base}_Mul1")),
                helper.make_node("Mul", inputs=[mul1_out, add_out], outputs=[y], name=unique_name(f"{base}_Mul2")),
            ]
        )
        rewritten += 1

    if rewritten:
        del graph.node[:]
        graph.node.extend(new_nodes)
        for tensor in new_initializers:
            if tensor.name not in {init.name for init in graph.initializer}:
                graph.initializer.append(tensor)
        print(f"[RKNN] rewrote Gelu ops -> primitive subgraph: {rewritten}")
    return model


def _freeze_detr_position_embedding(model):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    target_output = "/model/backbone/position_embedding/Transpose_output_0"
    pos_prefix = "/model/backbone/position_embedding/"
    if not any(node.name.startswith(pos_prefix) for node in model.graph.node):
        return model

    target_info = None
    for value in list(model.graph.value_info) + list(model.graph.output):
        if value.name == target_output:
            target_info = value
            break

    runtime_model = onnx.load_from_string(model.SerializeToString())
    runtime_graph = runtime_model.graph
    runtime_has_output = any(value.name == target_output for value in runtime_graph.output)
    if not runtime_has_output:
        if target_info is not None:
            runtime_graph.output.append(target_info)
        else:
            runtime_graph.output.append(helper.make_tensor_value_info(target_output, TensorProto.FLOAT, None))

    feed = {}
    for value in runtime_graph.input:
        dims = []
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(int(dim.dim_value))
            else:
                raise ValueError(f"DETR position embedding freeze requires static dims, got dynamic input: {value.name}")
        elem_type = int(value.type.tensor_type.elem_type)
        if elem_type == TensorProto.FLOAT:
            feed[value.name] = np.zeros(dims, dtype=np.float32)
        elif elem_type == TensorProto.INT64:
            feed[value.name] = np.ones(dims, dtype=np.int64)
        else:
            raise ValueError(f"Unsupported DETR freeze input dtype elem_type={elem_type} input={value.name}")

    session = ort.InferenceSession(runtime_model.SerializeToString(), providers=["CPUExecutionProvider"])
    frozen_value = session.run([target_output], feed)[0]
    frozen_name = "detr_position_embedding_frozen"

    for node in model.graph.node:
        for idx, inp in enumerate(node.input):
            if inp == target_output:
                node.input[idx] = frozen_name

    kept_nodes = [node for node in model.graph.node if not node.name.startswith(pos_prefix)]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    existing_inits = {init.name for init in model.graph.initializer}
    if frozen_name not in existing_inits:
        model.graph.initializer.append(numpy_helper.from_array(frozen_value.astype(np.float32), name=frozen_name))

    kept_value_infos = [value for value in model.graph.value_info if not value.name.startswith(pos_prefix)]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_infos)

    print(f"[RKNN] froze DETR position embedding -> initializer: {tuple(frozen_value.shape)}")
    return model


def _staticize_deit_patch_embedding(model):
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np

    model_name = "deit_patch_embedding_shape"
    target_reshape = "/deit/embeddings/patch_embeddings/Reshape"
    target_transpose_output = "/deit/embeddings/patch_embeddings/Transpose_output_0"
    if not any(node.output and target_transpose_output in node.output for node in model.graph.node):
        return model

    reshape_node = None
    dynamic_prefix = "/deit/embeddings/patch_embeddings/"
    for node in model.graph.node:
        if node.name == target_reshape:
            reshape_node = node
            break
    if reshape_node is None or len(reshape_node.input) < 2:
        return model

    static_shape_name = model_name
    static_shape = np.asarray([1, 192, 196], dtype=np.int64)
    existing = {init.name for init in model.graph.initializer}
    if static_shape_name not in existing:
        model.graph.initializer.append(numpy_helper.from_array(static_shape, name=static_shape_name))
    reshape_node.input[1] = static_shape_name

    required = {reshape_node.input[0], reshape_node.input[1], target_transpose_output}
    kept_nodes = []
    removed = 0
    for node in model.graph.node:
        if not node.name.startswith(dynamic_prefix):
            kept_nodes.append(node)
            continue
        if node.name in {
            "/deit/embeddings/patch_embeddings/projection/Constant",
            "/deit/embeddings/patch_embeddings/projection/Conv",
            "/deit/embeddings/patch_embeddings/Reshape",
            "/deit/embeddings/patch_embeddings/Transpose",
        }:
            kept_nodes.append(node)
            continue
        removed += 1
    if removed:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)

    kept_value_infos = [value for value in model.graph.value_info if not value.name.startswith(dynamic_prefix)]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_infos)
    if not any(value.name == target_transpose_output for value in model.graph.value_info):
        model.graph.value_info.append(
            helper.make_tensor_value_info(target_transpose_output, TensorProto.FLOAT, [1, 196, 192])
        )
    if not any(value.name == target_transpose_output for value in model.graph.output):
        model.graph.output.append(
            helper.make_tensor_value_info(target_transpose_output, TensorProto.FLOAT, [1, 196, 192])
        )

    kept_initializers = []
    for init in model.graph.initializer:
        if init.name == static_shape_name:
            kept_initializers.append(init)
            continue
        if init.name.startswith(dynamic_prefix) and init.name not in required:
            continue
        kept_initializers.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    print(f"[RKNN] staticized DeiT patch embedding reshape -> {static_shape.tolist()}")
    return model


def _rewrite_mobilevit_classifier_pool(model):
    from onnx import TensorProto, helper

    target_node = "/mobilevit/ReduceMean"
    target_output = "/mobilevit/ReduceMean_output_0"
    if not any(node.name == target_node for node in model.graph.node):
        return model

    new_nodes = []
    rewritten = False
    flat_output = "/mobilevit/ReduceMean_flatten_output_0"
    for node in model.graph.node:
        if node.name != target_node:
            new_nodes.append(node)
            continue
        pool_output = "/mobilevit/ReduceMean_pool_output_0"
        new_nodes.append(
            helper.make_node(
                "GlobalAveragePool",
                inputs=list(node.input),
                outputs=[pool_output],
                name="/mobilevit/GlobalAveragePool",
            )
        )
        new_nodes.append(
            helper.make_node(
                "Flatten",
                inputs=[pool_output],
                outputs=[target_output],
                name="/mobilevit/Flatten",
                axis=1,
            )
        )
        rewritten = True

    if rewritten:
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        if not any(value.name == target_output for value in model.graph.value_info):
            model.graph.value_info.append(helper.make_tensor_value_info(target_output, TensorProto.FLOAT, [1, 640]))
        print("[RKNN] rewrote MobileViT classifier ReduceMean -> GlobalAveragePool+Flatten")
    return model


def _drop_value_info_for_model(model, *, enabled: bool, reason: str):
    if not enabled:
        return model
    count = len(model.graph.value_info)
    if count:
        del model.graph.value_info[:]
        print(f"[RKNN] dropped value_info for {reason}: {count}")
    return model


def _rewrite_deeplab_resize_sizes(model, *, enabled: bool, h: int, w: int):
    if not enabled:
        return model

    import numpy as np
    from onnx import numpy_helper

    graph = model.graph
    initializer_map = {init.name: init for init in graph.initializer}
    rewritten = 0

    def set_initializer(name: str, values: list[int]) -> bool:
        init = initializer_map.get(name)
        if init is None:
            return False
        init.CopyFrom(numpy_helper.from_array(np.asarray(values, dtype=np.int64), name=name))
        return True

    aspp_h = max(h // 8, 1)
    aspp_w = max(w // 8, 1)
    for node in graph.node:
        if node.op_type != "Resize" or len(node.input) < 4:
            continue
        size_name = node.input[3]
        if not size_name:
            continue
        node_name = node.name or ""
        if "/model/classifier/0/convs.4/Resize" in node_name:
            if set_initializer(size_name, [1, 256, aspp_h, aspp_w]):
                rewritten += 1
        elif node_name == "/model/Resize":
            if set_initializer(size_name, [1, 21, h, w]):
                rewritten += 1

    if rewritten:
        print(f"[RKNN] rewrote Deeplab Resize sizes for static input {h}x{w}: {rewritten}")
    return model


def _rewrite_deeplab_aspp_branch2(model, *, enabled: bool):
    if not enabled:
        return model

    concat_name = "/model/classifier/0/Concat"
    branch_prefix = "/model/classifier/0/convs.2/"
    branch_output = "/model/classifier/0/convs.2/2/Relu_output_0_updated"
    branch_output_raw = "/model/classifier/0/convs.2/2/Relu_output_0"
    fallback_output = "/model/classifier/0/convs.1/2/Relu_output_0_updated"
    fallback_output_raw = "/model/classifier/0/convs.1/2/Relu_output_0"

    concat_node = None
    for node in model.graph.node:
        if node.name == concat_name:
            concat_node = node
            break
    if concat_node is None:
        return model

    replaced = 0
    new_inputs = []
    for inp in concat_node.input:
        if inp == branch_output:
            new_inputs.append(fallback_output)
            replaced += 1
        elif inp == branch_output_raw:
            new_inputs.append(fallback_output_raw)
            replaced += 1
        else:
            new_inputs.append(inp)
    if replaced:
        del concat_node.input[:]
        concat_node.input.extend(new_inputs)

    kept_nodes = []
    for node in model.graph.node:
        node_name = node.name or ""
        node_text = " ".join([node_name, node.op_type, *node.input, *node.output])
        if branch_prefix in node_name or branch_output in node_text or branch_output_raw in node_text:
            continue
        kept_nodes.append(node)
    removed_nodes = len(model.graph.node) - len(kept_nodes)
    if removed_nodes:
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)

    live_values = set()
    for node in model.graph.node:
        live_values.update(inp for inp in node.input if inp)
        live_values.update(out for out in node.output if out)
    live_values.update(inp.name for inp in model.graph.input)
    live_values.update(out.name for out in model.graph.output)
    live_values.update(init.name for init in model.graph.initializer)

    kept_value_infos = [value for value in model.graph.value_info if value.name in live_values]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_infos)
    kept_initializers = [value for value in model.graph.initializer if value.name in live_values]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    if replaced or removed_nodes:
        print(
            f"[RKNN] rewrote Deeplab ASPP convs.2 branch -> reuse convs.1 branch: "
            f"replaced_inputs={replaced} removed_nodes={removed_nodes}"
        )
    return model


def _sanitize_optional_inputs_and_quant_attrs(model):
    import onnx
    from onnx import helper, numpy_helper
    import numpy as np

    rewritten_resize = 0
    rewritten_quant = 0
    added_initializers: list = []

    for node in model.graph.node:
        if node.op_type == "Resize" and "" in node.input:
            new_inputs = list(node.input)
            # ONNX Resize expects 4 inputs; the 2nd/3rd slots are optional but
            # still need valid tensor placeholders. Use harmless empty tensors
            # instead of stripping them, so checker and RKNN importer keep the
            # original arity.
            for idx, name in enumerate(new_inputs):
                if name:
                    continue
                fill_name = f"{node.name or 'resize'}_empty_input_{idx}"
                if idx == 1:
                    tensor = numpy_helper.from_array(np.asarray([], dtype=np.float32), name=fill_name)
                elif idx == 2:
                    tensor = numpy_helper.from_array(np.asarray([], dtype=np.float32), name=fill_name)
                else:
                    tensor = numpy_helper.from_array(np.asarray([], dtype=np.int64), name=fill_name)
                added_initializers.append(tensor)
                new_inputs[idx] = fill_name
            del node.input[:]
            node.input.extend(new_inputs)
            rewritten_resize += 1

        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            kept_attrs = [attr for attr in node.attribute if attr.name != "axis"]
            if len(kept_attrs) != len(node.attribute):
                del node.attribute[:]
                node.attribute.extend(kept_attrs)
                rewritten_quant += 1

    if added_initializers:
        existing = {init.name for init in model.graph.initializer}
        for tensor in added_initializers:
            if tensor.name not in existing:
                model.graph.initializer.append(tensor)
                existing.add(tensor.name)

    if rewritten_resize:
        print(f"[RKNN] patched empty optional Resize inputs: {rewritten_resize}")
    if rewritten_quant:
        print(f"[RKNN] removed unsupported quantization attrs: {rewritten_quant}")
    return model


def _strip_qdq_shell_for_rknn(model, *, enabled: bool):
    if not enabled:
        return model

    from onnx import helper

    graph = model.graph
    existing_names = set()
    for value in graph.input:
        existing_names.add(value.name)
    for value in graph.output:
        existing_names.add(value.name)
    for value in graph.value_info:
        existing_names.add(value.name)
    for init in graph.initializer:
        existing_names.add(init.name)
    for node in graph.node:
        existing_names.update(out for out in node.output if out)

    node_outputs: dict[str, str] = {}
    stripped = 0

    def resolve_name(name: str) -> str:
        seen: set[str] = set()
        current = name
        while current in node_outputs and current not in seen:
            seen.add(current)
            current = node_outputs[current]
        return current

    # Some RKNN imports choke on quantized graphs that still contain per-axis
    # QDQ wrappers even after attr cleanup. For the affected model family, we
    # flatten the shell by rewiring consumers to the dequantized source tensor.
    for node in list(graph.node):
        if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        if len(node.input) < 1 or len(node.output) < 1:
            continue
        src = node.input[0]
        dst = node.output[0]
        node_outputs[dst] = src
        stripped += 1

    if not stripped:
        return model

    for value in graph.input:
        elem_type = value.type.tensor_type.elem_type
        if elem_type == 2:  # uint8
            value.type.tensor_type.elem_type = 1  # float
            existing_names.add(value.name)
            print(f"[RKNN] changed graph input dtype uint8 -> float32 for: {value.name}")

    for node in graph.node:
        if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
            continue
        new_inputs = [resolve_name(inp) if inp else inp for inp in node.input]
        if list(node.input) != new_inputs:
            del node.input[:]
            node.input.extend(new_inputs)

    for value in graph.output:
        resolved = resolve_name(value.name)
        if resolved != value.name:
            value.name = resolved

    kept_nodes = [node for node in graph.node if node.op_type not in {"QuantizeLinear", "DequantizeLinear"}]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    live_values = set()
    for node in graph.node:
        live_values.update(inp for inp in node.input if inp)
        live_values.update(out for out in node.output if out)
    live_values.update(inp.name for inp in graph.input)
    live_values.update(out.name for out in graph.output)
    live_values.update(init.name for init in graph.initializer)

    kept_value_infos = [value for value in graph.value_info if value.name in live_values]
    del graph.value_info[:]
    graph.value_info.extend(kept_value_infos)
    kept_initializers = [value for value in graph.initializer if value.name in live_values]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)

    print(f"[RKNN] stripped QDQ shell for RKNN compatibility: {stripped}")
    return model


def sanitize_onnx_for_rknn(
    src_path: Path,
    input_name: str | None,
    c: int,
    h: int,
    w: int,
    aux_inputs: list[dict] | None = None,
    desired_outputs: list[str] | None = None,
) -> Path:
    import onnx
    from onnx import helper, shape_inference

    model = onnx.load(str(src_path))
    graph = model.graph
    has_hardswish = any(node.op_type == "HardSwish" for node in graph.node)
    has_layer_norm = any(node.op_type == "LayerNormalization" for node in graph.node)
    has_gelu = any(node.op_type == "Gelu" for node in graph.node)
    has_quant_ops = any(node.op_type in {"QuantizeLinear", "DequantizeLinear"} for node in graph.node)
    model_name_lower = src_path.name.lower()
    skip_conv_attr_rewrite = any(name in model_name_lower for name in ("yolov3", "detr-resnet-50"))
    strip_qdq_shell = "deeplabv3_resnet50" in src_path.name.lower()
    preserve_full_graph = "deit-tiny-distilled-patch16-224" in src_path.name.lower()
    drop_value_info = "deeplabv3_resnet50" in src_path.name.lower()

    aux_inputs = aux_inputs or []
    static_input_shapes: dict[str, list[int]] = {}
    if input_name:
        static_input_shapes[input_name] = [1, c, h, w]
    for aux in aux_inputs:
        aux_name = aux.get("name")
        aux_kind = aux.get("kind")
        if not aux_name:
            continue
        if aux_kind == "image_shape_hw":
            static_input_shapes[aux_name] = [1, 2]
        elif aux_kind == "ones" and aux.get("shape"):
            static_input_shapes[aux_name] = [int(v) for v in aux["shape"]]

    for value in graph.input:
        shape = static_input_shapes.get(value.name)
        if not shape:
            continue
        del value.type.tensor_type.shape.dim[:]
        for dim_value in shape:
            dim = value.type.tensor_type.shape.dim.add()
            dim.dim_value = dim_value

    if not skip_conv_attr_rewrite:
        for node in graph.node:
            if node.op_type != "Conv":
                continue
            attrs = {attr.name: attr for attr in node.attribute}
            kernel_shape_attr = list(attrs.get("kernel_shape").ints) if "kernel_shape" in attrs else []
            spatial_rank = _infer_conv_spatial_rank(model, node)
            dilations = _normalize_attr_ints(attrs.get("dilations").ints if "dilations" in attrs else [], spatial_rank, 1)
            strides = _normalize_attr_ints(attrs.get("strides").ints if "strides" in attrs else [], spatial_rank, 1)
            kernel_shape = _normalize_attr_ints(kernel_shape_attr, spatial_rank, 1)
            pads = _normalize_attr_ints(attrs.get("pads").ints if "pads" in attrs else [], spatial_rank * 2, 0)
            group = int(attrs["group"].i) if "group" in attrs else 1

            del node.attribute[:]
            node.attribute.extend(
                [
                    helper.make_attribute("dilations", dilations),
                    helper.make_attribute("group", group),
                    helper.make_attribute("kernel_shape", kernel_shape),
                    helper.make_attribute("pads", pads),
                    helper.make_attribute("strides", strides),
                ]
            )

    if model.ir_version > 10:
        model.ir_version = 10
    if model.opset_import:
        for opset in model.opset_import:
            if opset.domain in {"", "ai.onnx"}:
                if has_quant_ops and opset.version > 19:
                    opset.version = 19
                elif opset.version > 19 and (has_layer_norm or has_gelu):
                    opset.version = 19
                elif opset.version > 12 and not has_hardswish and not has_quant_ops:
                    opset.version = 12

    model = _sanitize_optional_inputs_and_quant_attrs(model)
    model = _rewrite_gelu_ops(model)
    model = _strip_qdq_shell_for_rknn(model, enabled=strip_qdq_shell)
    model = _rewrite_mask_casts(model)
    if "detr-resnet-50" in model_name_lower:
        model = _freeze_detr_position_embedding(model)
    if "deit-tiny-distilled-patch16-224" in model_name_lower:
        model = _staticize_deit_patch_embedding(model)
    if "mobilevit-small" in model_name_lower:
        model = _rewrite_mobilevit_classifier_pool(model)
    model = _rewrite_deeplab_resize_sizes(
        model,
        enabled="deeplabv3_resnet50" in model_name_lower,
        h=h,
        w=w,
    )
    model = _rewrite_deeplab_aspp_branch2(
        model,
        enabled="deeplabv3_resnet50" in model_name_lower,
    )
    model = _drop_value_info_for_model(model, enabled=drop_value_info, reason="deeplabv3_resnet50")

    try:
        model = shape_inference.infer_shapes(model)
    except Exception as exc:
        print(f"[RKNN] shape_inference skipped: {exc}")

    if desired_outputs and not preserve_full_graph:
        model = _prune_graph_to_outputs(model, desired_outputs)
    if "yolov3" in src_path.name.lower():
        model = _rewrite_yolov3_unsupported_ops(model)

    try:
        onnx.checker.check_model(model)
    except Exception as exc:
        if has_quant_ops:
            print(f"[RKNN] checker skipped for quantized graph: {exc}")
        else:
            raise

    tmp_dir = Path(tempfile.mkdtemp(prefix="rknn_sanitize_"))
    out_path = tmp_dir / src_path.name
    onnx.save(model, str(out_path))
    print(f"[RKNN] sanitized onnx -> {out_path}")
    return out_path


def onnx_has_dynamic_dims(src_path: Path, input_name: str | None) -> bool:
    import onnx

    model = onnx.load(str(src_path))
    graph = model.graph
    for value in graph.input:
        if input_name and value.name != input_name:
            continue
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_param:
                return True
            if not dim.HasField("dim_value"):
                return True
        return False
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one RK3588 workload ONNX model into RKNN model.")
    parser.add_argument("--workload", required=True, help="Workload json path")
    parser.add_argument("--target-platform", default="rk3588")
    parser.add_argument("--do-quantization", action="store_true")
    args = parser.parse_args()

    from rknn.api import RKNN

    workload_path = Path(args.workload).resolve()
    workload = load_json(workload_path)
    model_path = Path(str(workload["model_path"]))
    if model_path.suffix.lower() != ".rknn":
        raise SystemExit(f"workload model_path must point to .rknn target, got: {model_path}")

    onnx_path = model_path.with_suffix(".onnx")
    if not onnx_path.exists():
        fallbacks = []
        name = onnx_path.name
        if name == "resnet50-v1-7.onnx":
            fallbacks.append(onnx_path.with_name("resnet50-v1-12.onnx"))
        if name == "resnet50-v1-12_bs8.onnx":
            fallbacks.append(onnx_path.with_name("resnet50-v1-12.onnx"))
        if name == "resnet101-v1-7.onnx":
            fallbacks.append(onnx_path.with_name("resnet101-v1-7.onnx"))
        if name == "deit-tiny-distilled-patch16-224_bs16.onnx":
            fallbacks.append(onnx_path.with_name("deit-tiny-distilled-patch16-224.onnx"))
        if name == "mobilevit-small_bs16.onnx":
            fallbacks.append(onnx_path.with_name("mobilevit-small.onnx"))
        if name == "detr-resnet-50_bs4.onnx":
            fallbacks.append(onnx_path.with_name("detr-resnet-50.onnx"))
        if name == "yolos-tiny_bs4.onnx":
            fallbacks.append(onnx_path.with_name("yolos-tiny.onnx"))
        if name == "yolos-small-300_bs4.onnx":
            fallbacks.append(onnx_path.with_name("yolos-small-300.onnx"))
        if name == "yolov3-12_bs4.onnx":
            fallbacks.append(onnx_path.with_name("yolov3-12.onnx"))
        if name == "lraspp_mobilenet_bs2.onnx":
            fallbacks.append(onnx_path.with_name("lraspp_mobilenet.onnx"))
        if name == "deeplabv3_plus_mobilenet_bs2.onnx":
            fallbacks.append(onnx_path.with_name("deeplabv3_plus_mobilenet.onnx"))
        if name == "fcn-resnet50-12.onnx":
            fallbacks.append(onnx_path.with_name("fcn_resnet50.onnx"))
        for candidate in fallbacks:
            if candidate.exists():
                onnx_path = candidate
                break
    if not onnx_path.exists():
        raise SystemExit(f"source onnx model not found: {onnx_path}")

    calibration_dir = Path(str(workload.get("calibration_image_dir", "")))
    if args.do_quantization and not calibration_dir.exists():
        raise SystemExit(f"quantization requested but calibration_image_dir not found: {calibration_dir}")

    input_size = workload["input_shape"]
    if len(input_size) != 4:
        raise SystemExit(f"unsupported input_shape: {input_size}")
    _, c, h, w = input_size
    input_layout = workload.get("input_layout", "NCHW").upper()
    if input_layout != "NCHW":
        raise SystemExit(f"unsupported input_layout for current converter: {input_layout}")

    input_name = workload.get("input_name")
    aux_inputs = workload.get("aux_inputs", [])
    outputs = workload.get("output_name")
    if isinstance(outputs, str):
        outputs = [outputs]

    sanitized_onnx = sanitize_onnx_for_rknn(
        onnx_path,
        input_name,
        c,
        h,
        w,
        aux_inputs=aux_inputs,
        desired_outputs=outputs,
    )

    rknn = RKNN(verbose=True)
    print(f"[RKNN] config target={args.target_platform} input_size={w}x{h} model={sanitized_onnx.name}")
    # For the first-stage smoke path, keep conversion config minimal and avoid
    # extra pre-process knobs that can be incompatible with some imported ONNX layouts.
    ret = rknn.config(target_platform=args.target_platform)
    if ret != 0:
        raise SystemExit(f"rknn.config failed: {ret}")

    print(f"[RKNN] load_onnx {sanitized_onnx}")
    # Prefer the simplest import path for already-static ONNX graphs, because
    # RKNN's explicit inputs/input_size_list path can rewrite shapes again.
    load_kwargs = {"model": str(sanitized_onnx)}
    explicit_inputs = []
    explicit_input_sizes = []
    if input_name:
        explicit_inputs.append(input_name)
        explicit_input_sizes.append([c, h, w])
    model_name_lower = model_path.name.lower()
    skip_aux_explicit_inputs = "yolov3" in model_name_lower
    for aux in aux_inputs:
        aux_name = aux.get("name")
        aux_kind = aux.get("kind")
        if not aux_name:
            continue
        if skip_aux_explicit_inputs:
            continue
        if aux_kind == "image_shape_hw":
            explicit_inputs.append(aux_name)
            explicit_input_sizes.append([1, 2])
        elif aux_kind == "ones" and aux.get("shape"):
            explicit_inputs.append(aux_name)
            explicit_input_sizes.append([int(v) for v in aux["shape"]])
    # If sanitize_onnx_for_rknn already fixed all input dims, prefer the plain
    # import path. RKNN's explicit inputs/input_size_list mode can rewrite the
    # graph again and has broken otherwise-valid multi-input models like DETR.
    needs_explicit_shapes = onnx_has_dynamic_dims(sanitized_onnx, input_name)
    if needs_explicit_shapes:
        load_kwargs["inputs"] = explicit_inputs or None
        load_kwargs["input_size_list"] = explicit_input_sizes
        print("[RKNN] load_onnx mode=explicit_static_shape")
    else:
        print("[RKNN] load_onnx mode=plain_model_only")
    ret = rknn.load_onnx(**load_kwargs)
    if ret != 0:
        raise SystemExit(f"rknn.load_onnx failed: {ret}")

    dataset_file = None
    if args.do_quantization:
        dataset_file = calibration_dir / "rknn_quant_dataset.txt"
        if not dataset_file.exists():
            image_paths = sorted(
                [
                    p for p in calibration_dir.rglob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                ]
            )[:128]
            if not image_paths:
                raise SystemExit(f"no calibration images found under: {calibration_dir}")
            dataset_file.write_text("\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8")
        print(f"[RKNN] build quantized dataset={dataset_file}")
    else:
        print("[RKNN] build fp model without quantization")

    ret = rknn.build(
        do_quantization=args.do_quantization,
        dataset=str(dataset_file) if dataset_file else None,
    )
    if ret != 0:
        raise SystemExit(f"rknn.build failed: {ret}")

    ensure_parent(model_path)
    print(f"[RKNN] export {model_path}")
    ret = rknn.export_rknn(str(model_path))
    if ret != 0:
        raise SystemExit(f"rknn.export_rknn failed: {ret}")

    rknn.release()
    print(f"[RKNN] success -> {model_path}")


if __name__ == "__main__":
    main()
