"""Load a local tied-weight BF16 causal model without mapping the full weights file."""
import hashlib
import json
import struct
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig


def interpolate_weights(model, other, weight):
    current = dict(model.named_parameters())
    updates = dict(other.named_parameters())
    if current.keys() != updates.keys():
        raise ValueError('Checkpoint parameter names differ')
    with torch.no_grad():
        for name, parameter in current.items():
            update = updates[name]
            if parameter.shape != update.shape:
                raise ValueError(f'Checkpoint parameter shape differs: {name}')
            parameter.copy_(torch.lerp(parameter.float(), update.float(), weight))


def read_bf16_weights(weight_path, expected=None):
    with weight_path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError('Incomplete safetensors header')
        header_length = struct.unpack('<Q', raw)[0]
        if not 1 <= header_length <= 10_000_000:
            raise ValueError('Unexpected safetensors header size')
        header = json.loads(stream.read(header_length))
        tensor_names = set(header) - {'__metadata__'}
        if expected is not None and tensor_names != expected:
            raise ValueError(f'Unexpected checkpoint keys in {weight_path.name}')
        data_start = 8 + header_length
        for name in sorted(tensor_names):
            spec = header[name]
            if spec['dtype'] != 'BF16':
                raise ValueError(f'Unsupported tensor dtype: {name}')
            start, end = spec['data_offsets']
            stream.seek(data_start + start)
            payload = bytearray(end - start)
            if stream.readinto(payload) != len(payload):
                raise ValueError(f'Incomplete tensor: {name}')
            tensor = torch.frombuffer(payload, dtype=torch.bfloat16).reshape(spec['shape'])
            yield name, tensor, payload


def buffered_state_dict(model_path):
    index = model_path / 'model.safetensors.index.json'
    if not index.is_file():
        return {name: tensor for name, tensor, _ in read_bf16_weights(model_path / 'model.safetensors')}
    weight_map = json.loads(index.read_text(encoding='utf-8'))['weight_map']
    shards = {}
    for name, shard in weight_map.items():
        if Path(shard).name != shard:
            raise ValueError(f'Expected a local shard filename, got {shard}')
        shards.setdefault(shard, set()).add(name)
    return {name: tensor for shard, expected in shards.items()
            for name, tensor, _ in read_bf16_weights(model_path / shard, expected)}


def load_streamed_model(model_path: Path, verify_weights: bool = True):
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if not config.tie_word_embeddings:
        raise ValueError('Only tied embedding models are supported')
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.bfloat16)
    expected = set(model.state_dict()) - {'lm_head.weight'}
    for name, tensor, payload in read_bf16_weights(model_path / 'model.safetensors', expected):
        set_module_tensor_to_device(model, name, 'cuda', value=tensor)
        if verify_weights:
            actual = model.get_parameter(name).detach().view(torch.uint8).view(-1)
            digest = hashlib.sha256()
            for offset in range(0, actual.numel(), 4 * 1024**2):
                digest.update(memoryview(actual[offset:offset + 4 * 1024**2].cpu().numpy()))
            if digest.digest() != hashlib.sha256(payload).digest():
                raise ValueError(f'Loaded tensor differs from checkpoint: {name}')
    model.tie_weights()
    model.generation_config = GenerationConfig.from_pretrained(model_path, local_files_only=True)
    if any(t.device.type == 'meta' for t in model.state_dict().values()):
        raise ValueError('Unloaded parameters remain')
    if model.lm_head.weight.data_ptr() != model.model.embed_tokens.weight.data_ptr():
        raise ValueError('Embedding weights are not tied')
    return model
