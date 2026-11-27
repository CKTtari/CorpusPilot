import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from chunked_causal_loss import causal_loss  # noqa: E402


def test_chunked_loss_and_gradients_match_model_loss():
    torch.manual_seed(42)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         tie_word_embeddings=True)
    model = AutoModelForCausalLM.from_config(config).eval()
    inputs = torch.randint(0, 128, (2, 19))
    standard = model(input_ids=inputs, labels=inputs).loss
    standard.backward()
    baseline = {name: value.grad.clone() for name, value in model.named_parameters() if value.grad is not None}
    model.zero_grad(set_to_none=True)
    chunked = causal_loss(model, inputs, chunk_size=5)
    chunked.backward()
    assert torch.allclose(chunked, standard, atol=1e-6, rtol=1e-6)
    actual = {name: value.grad for name, value in model.named_parameters() if value.grad is not None}
    assert actual.keys() == baseline.keys()
    for name in baseline:
        assert torch.allclose(actual[name], baseline[name], atol=1e-6, rtol=1e-5), name


def test_chunked_loss_supports_a_peft_causal_lm():
    peft = pytest.importorskip('peft')
    LoraConfig, get_peft_model = peft.LoraConfig, peft.get_peft_model

    torch.manual_seed(7)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         tie_word_embeddings=True)
    base = AutoModelForCausalLM.from_config(config).eval()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
                                            task_type='CAUSAL_LM')).eval()
    inputs = torch.randint(0, 128, (1, 13))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if 'lora_B' in name:
                parameter.normal_(mean=0, std=0.02)
    standard = model(input_ids=inputs, labels=inputs).loss
    standard.backward()
    baseline = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                if parameter.requires_grad and parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    value = causal_loss(model, inputs, chunk_size=4)
    value.backward()
    actual = {name: parameter.grad for name, parameter in model.named_parameters()
              if parameter.requires_grad and parameter.grad is not None}
    assert torch.allclose(value, standard, atol=1e-6, rtol=1e-6)
    assert actual.keys() == baseline.keys()
    for name in baseline:
        assert torch.allclose(actual[name], baseline[name], atol=1e-6, rtol=1e-5), name
