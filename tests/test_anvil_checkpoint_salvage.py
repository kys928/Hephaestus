"""Cold serialized-tensor recovery and read-only memory budgeting."""
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from hephaestus.training.anvil_checkpoint_salvage import verify_saved_model
from hephaestus.training.anvil_sequential import tensor_fingerprint
from hephaestus.training import anvil_bounded_adamw as bounded


def test_serialized_model_cold_comparison_and_exact_tied_alias(tmp_path):
    class Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(7, 3)
            self.head = torch.nn.Linear(3, 7, bias=False)
            self.head.weight = self.embed.weight
            self.other = torch.nn.Parameter(torch.ones(3))

    a = Tied()
    b = Tied()
    b.load_state_dict(a.state_dict(), strict=True)
    directory = tmp_path / "model"
    directory.mkdir()
    save_file(
        {"embed.weight": a.embed.weight.detach(), "other": a.other.detach()},
        str(directory / "model.safetensors"),
    )
    assert verify_saved_model(b, tmp_path) == tensor_fingerprint(a.state_dict())
    with torch.no_grad():
        b.other.add_(1)
    with pytest.raises(ValueError, match="cold-loaded tensor differs"):
        verify_saved_model(b, tmp_path)
    b.load_state_dict(a.state_dict(), strict=True)
    b.head.weight = torch.nn.Parameter(b.head.weight.detach().clone())
    with pytest.raises(PermissionError, match="roster differs"):
        verify_saved_model(b, tmp_path)


def test_mistral3_serialized_prefixes_map_to_wrapped_state_dict(tmp_path):
    class Mistral3Like(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="mistral3")
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed_tokens = torch.nn.Embedding(5, 3)
            self.lm_head = torch.nn.Linear(3, 5, bias=False)

    original = Mistral3Like()
    restored = Mistral3Like()
    restored.load_state_dict(original.state_dict(), strict=True)
    directory = tmp_path / "model"
    directory.mkdir()
    save_file(
        {
            "language_model.model.embed_tokens.weight":
                original.model.language_model.embed_tokens.weight.detach(),
            "language_model.lm_head.weight": original.lm_head.weight.detach(),
        },
        str(directory / "model.safetensors"),
    )
    assert verify_saved_model(restored, tmp_path) == tensor_fingerprint(original.state_dict())


def test_mistral3_mapping_rejects_unknown_names(tmp_path):
    class Mistral3Like(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="mistral3")
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed_tokens = torch.nn.Embedding(5, 3)

    model = Mistral3Like()
    directory = tmp_path / "model"
    directory.mkdir()
    save_file(
        {"language_model.model.not_a_real_tensor": torch.ones(2)},
        str(directory / "model.safetensors"),
    )
    with pytest.raises(PermissionError, match="unexpected serialized tensor name"):
        verify_saved_model(model, tmp_path)


def test_read_only_verification_does_not_inherit_optimizer_reserve(tmp_path, monkeypatch):
    GIB = bounded.GIB
    (tmp_path / "model").mkdir()
    file = tmp_path / "model" / "fixture"
    file.write_bytes(b"fixture")
    evictions = []
    monkeypatch.setattr(bounded, "drop_file_cache", lambda path: evictions.append(path))
    monkeypatch.setattr(bounded, "available_cores", lambda: 16)
    monkeypatch.setattr(bounded, "host_memory", lambda: (94_000_000_000, 3 * GIB))
    with pytest.raises(RuntimeError):
        bounded.worker_count(3 * GIB, 16)
    assert bounded.verification_workers(tmp_path) == 2
    assert file in evictions
    monkeypatch.setattr(bounded, "host_memory", lambda: (94_000_000_000, GIB))
    with pytest.raises(RuntimeError, match="bounded checkpoint reader"):
        bounded.verification_workers(tmp_path)


@pytest.fixture
def mapped_checkpoint(tmp_path):
    class Mistral3Like(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="mistral3")
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed_tokens = torch.nn.Embedding(5, 3)
            self.lm_head = torch.nn.Linear(3, 5, bias=False)

    model = Mistral3Like()
    directory = tmp_path / "model"
    directory.mkdir()
    serialized = {
        "language_model.model.embed_tokens.weight":
            model.model.language_model.embed_tokens.weight.detach().clone(),
        "language_model.lm_head.weight": model.lm_head.weight.detach().clone(),
    }
    return model, directory, serialized


@pytest.mark.parametrize("duplicate_kind", ["raw", "canonical_alias"])
def test_mistral3_duplicate_across_shards_rejected(mapped_checkpoint, tmp_path, duplicate_kind):
    model, directory, serialized = mapped_checkpoint
    save_file(serialized, str(directory / "a.safetensors"))
    duplicate = "language_model.model.embed_tokens.weight"
    if duplicate_kind == "canonical_alias":
        duplicate = "model.language_model.embed_tokens.weight"
    save_file({duplicate: serialized["language_model.model.embed_tokens.weight"]},
              str(directory / "b.safetensors"))
    with pytest.raises(PermissionError, match="duplicate serialized tensor after name mapping"):
        verify_saved_model(model, tmp_path)


@pytest.mark.parametrize("defect", ["missing", "shape", "dtype", "value"])
def test_mistral3_rejects_missing_or_changed_tensors(mapped_checkpoint, tmp_path, defect):
    model, directory, serialized = mapped_checkpoint
    name = "language_model.lm_head.weight"
    if defect == "missing":
        del serialized[name]
    elif defect == "shape":
        serialized[name] = serialized[name][:-1].clone()
    elif defect == "dtype":
        serialized[name] = serialized[name].double()
    else:
        serialized[name] = serialized[name] + 1
    save_file(serialized, str(directory / "model.safetensors"))
    exception = PermissionError if defect == "missing" else ValueError
    message = "roster differs" if defect == "missing" else "cold-loaded tensor differs"
    with pytest.raises(exception, match=message):
        verify_saved_model(model, tmp_path)


def test_mistral3_translation_not_available_to_other_architectures(mapped_checkpoint, tmp_path):
    model, directory, serialized = mapped_checkpoint
    model.config.model_type = "unrelated"
    save_file(serialized, str(directory / "model.safetensors"))
    with pytest.raises(PermissionError, match="unexpected serialized tensor name"):
        verify_saved_model(model, tmp_path)
    save_file({name: tensor.detach().clone() for name, tensor in model.state_dict().items()},
              str(directory / "model.safetensors"))
    assert verify_saved_model(model, tmp_path) == tensor_fingerprint(model.state_dict())


def test_mistral3_rejects_ambiguous_exact_and_translated_names(mapped_checkpoint, tmp_path):
    model, directory, serialized = mapped_checkpoint
    model.language_model = torch.nn.Module()
    model.language_model.model = torch.nn.Module()
    model.language_model.model.embed_tokens = torch.nn.Embedding(5, 3)
    save_file(serialized, str(directory / "model.safetensors"))
    with pytest.raises(PermissionError, match="ambiguous serialized tensor name"):
        verify_saved_model(model, tmp_path)


@pytest.mark.parametrize("legacy_format", [True, False])
def test_real_mistral3_multimodal_sharded_save_reload(tmp_path, legacy_format):
    # Exercise the actual Transformers vision-language architecture on CPU.
    # No model downloads, GPU allocation or optimizer steps.
    pytest.importorskip("transformers")
    from transformers import Mistral3Config, AutoModelForImageTextToText
    from safetensors import safe_open
    import json

    config = Mistral3Config(
        text_config={
            "model_type": "mistral", "vocab_size": 99,
            "hidden_size": 32, "intermediate_size": 37,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8,
            "max_position_embeddings": 512,
            "bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 4,
        },
        vision_config={
            "model_type": "pixtral", "hidden_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4,
            "intermediate_size": 37, "image_size": 30,
            "patch_size": 6, "num_channels": 3,
        },
        image_token_index=1,
        tie_word_embeddings=False,
    )
    original = AutoModelForImageTextToText.from_config(config).eval()
    directory = tmp_path / "model"
    original.save_pretrained(
        directory, max_shard_size="10KB", save_original_format=legacy_format
    )
    files = sorted(directory.glob("*.safetensors"))
    assert len(files) > 1
    names = set()
    for file in files:
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            keys = set(reader.keys())
            assert not (names & keys)
            names.update(keys)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    assert names == set(index["weight_map"])
    prefixes = (
        ("language_model.model.", "language_model.lm_head.",
         "vision_tower.", "multi_modal_projector.")
        if legacy_format else
        ("model.language_model.", "lm_head.",
         "model.vision_tower.", "model.multi_modal_projector.")
    )
    for prefix in prefixes:
        assert any(name.startswith(prefix) for name in names), prefix
    restored, info = AutoModelForImageTextToText.from_pretrained(
        directory, local_files_only=True, output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info.get(key), (key, info.get(key))
    assert verify_saved_model(restored, tmp_path) == tensor_fingerprint(original.state_dict())


@pytest.mark.parametrize("prefix", ["vision_tower", "multi_modal_projector"])
def test_mistral3_multimodal_duplicate_and_value_mismatch(tmp_path, mapped_checkpoint, prefix):
    model, directory, serialized = mapped_checkpoint
    component = torch.nn.Linear(3, 5, bias=False)
    setattr(model.model, prefix, component)
    name = prefix + ".weight"
    serialized[name] = component.weight.detach().clone()
    save_file(serialized, str(directory / "a.safetensors"))
    assert verify_saved_model(model, tmp_path) == tensor_fingerprint(model.state_dict())
    save_file({"model." + name: serialized[name]}, str(directory / "b.safetensors"))
    with pytest.raises(PermissionError, match="duplicate serialized tensor after name mapping"):
        verify_saved_model(model, tmp_path)
    (directory / "b.safetensors").unlink()
    serialized[name] = serialized[name] + 1
    save_file(serialized, str(directory / "a.safetensors"))
    with pytest.raises(ValueError, match="cold-loaded tensor differs"):
        verify_saved_model(model, tmp_path)
