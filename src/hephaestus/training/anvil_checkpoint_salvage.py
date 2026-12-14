"""Cold verification of an already sealed model, never a new optimizer step.

Legacy incident recovery has no surviving pre-serialization model digest.
Compare every persisted safetensors value with the strict cold-loaded model
and label that evidence separately. No equivalence to the missing in-memory
fingerprint is asserted.
"""
from pathlib import Path
from hephaestus.training.anvil_sequential import tensor_fingerprint


def _canonical_saved_name(name, state, *, model_type):
    """Translate known HF Mistral3 serialization prefixes to model state keys.

    Transformers 5.6.2 conversion_mapping.py aliases mistral3 to llava.
    Its complete four-prefix reverse serialization mapping includes text,
    output head, vision tower and multimodal projector. Match that pinned
    contract explicitly; reject ambiguity and never use suffix-only matches.
    """
    matches = {name} if name in state else set()
    if model_type == "mistral3":
        replacements = (
            ("language_model.model.", "model.language_model."),
            ("language_model.lm_head.", "lm_head."),
            ("vision_tower.", "model.vision_tower."),
            ("multi_modal_projector.", "model.multi_modal_projector."),
        )
        matches.update(
            target + name[len(source):]
            for source, target in replacements
            if name.startswith(source) and target + name[len(source):] in state
        )
    if not matches:
        raise PermissionError("unexpected serialized tensor name: " + name)
    if len(matches) != 1:
        raise PermissionError("ambiguous serialized tensor name: " + name)
    return next(iter(matches))


def verify_saved_model(model, path):
    import torch
    from safetensors import safe_open

    directory = Path(path) / "model"
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        raise PermissionError("sealed model has no safetensors")
    state = model.state_dict()
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    seen = set()
    stored_aliases = set()

    def alias(tensor):
        return (
            str(tensor.device), tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(), tuple(tensor.shape),
            tuple(tensor.stride()), str(tensor.dtype),
        )

    for file in files:
        if file.is_symlink():
            raise PermissionError("linked model tensor file")
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for saved_name in reader.keys():
                name = _canonical_saved_name(saved_name, state, model_type=model_type)
                if name in seen:
                    raise PermissionError("duplicate serialized tensor after name mapping: " + name)
                saved = reader.get_tensor(saved_name)
                actual = state[name]
                if (saved.shape != actual.shape or saved.dtype != actual.dtype
                        or tensor_fingerprint(saved) != tensor_fingerprint(actual)):
                    raise ValueError("cold-loaded tensor differs from sealed tensor: " + saved_name)
                seen.add(name)
                stored_aliases.add(alias(actual))
                del saved, actual

    # HF can omit exact tied aliases, but not independently stored state.
    if not seen or any(
        alias(tensor) not in stored_aliases
        for name, tensor in state.items() if name not in seen
    ):
        raise PermissionError("cold-loaded tensor roster differs from sealed model")
    return tensor_fingerprint(state)
