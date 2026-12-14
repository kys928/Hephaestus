"""Cold verification of an already sealed model, never a new optimizer step.

Legacy incident recovery has no surviving pre-serialization model digest.
Compare every persisted safetensors value with the strict cold-loaded model
and label that evidence separately. No equivalence to the missing in-memory
fingerprint is asserted.
"""
from pathlib import Path
from hephaestus.training.anvil_sequential import tensor_fingerprint

def verify_saved_model(model,path):
    import torch
    from safetensors import safe_open
    directory=Path(path)/"model"
    files=sorted(directory.glob("*.safetensors"))
    if not files:raise PermissionError("sealed model has no safetensors")
    state=model.state_dict()
    seen=set();stored_aliases=set()
    def alias(t):
        return (str(t.device),t.untyped_storage().data_ptr(),t.storage_offset(),
                tuple(t.shape),tuple(t.stride()),str(t.dtype))
    for file in files:
        if file.is_symlink():raise PermissionError("linked model tensor file")
        with safe_open(str(file),framework="pt",device="cpu") as reader:
            for name in reader.keys():
                if name in seen or name not in state:
                    raise PermissionError("unexpected or duplicate serialized tensor")
                saved=reader.get_tensor(name)
                actual=state[name]
                if (saved.shape!=actual.shape or saved.dtype!=actual.dtype
                        or tensor_fingerprint(saved)!=tensor_fingerprint(actual)):
                    raise ValueError("cold-loaded tensor differs from sealed tensor: "+name)
                seen.add(name);stored_aliases.add(alias(actual))
                del saved,actual
    # HF can omit exact tied aliases, but not independently stored state.
    if not seen or any(alias(t) not in stored_aliases for n,t in state.items() if n not in seen):
        raise PermissionError("cold-loaded tensor roster differs from sealed model")
    return tensor_fingerprint(state)
