"""The pinned historical date is explicit, narrow and fail-closed."""
from types import SimpleNamespace
import pytest
from hephaestus.llm.anvil_ctde_prompt_date import freeze_sequential_template,EVALUATOR_REPLAY_DATE

def test_freeze_evaluator_only():
    raw="{{ strftime_now('%B %d, %Y') }}"
    a=SimpleNamespace(chat_template=raw)
    b=SimpleNamespace(chat_template=raw)
    assert freeze_sequential_template("controller",a) is a
    assert a.chat_template==raw
    assert freeze_sequential_template("evaluator",b) is b
    assert b.chat_template=="{{ '"+EVALUATOR_REPLAY_DATE+"' }}"
    assert a.chat_template==raw
    for template in (None,"other",raw+raw,raw+"{{ strftime_now('%Y') }}"):
        with pytest.raises(PermissionError):
            freeze_sequential_template("evaluator",SimpleNamespace(chat_template=template))
