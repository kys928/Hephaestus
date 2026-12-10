"""Deterministic historical Evaluator prompt rendering for sequential CTDE.

The Dec 2 2026 replay qualification is the authority. Its exact original
tokenizer bytes are checked separately; no on-disk tokenizer is modified.
"""
import re

EVALUATOR_REPLAY_DATE="December 02, 2026"
_DATE_CALL=re.compile(r"""strftime_now\(\s*['"]%B %d, %Y['"]\s*\)""")

def freeze_sequential_template(role,tokenizer):
    """Pin only the verified Granite dynamic date in the in-memory tokenizer."""
    if role!="evaluator":
        return tokenizer
    template=getattr(tokenizer,"chat_template",None)
    if not isinstance(template,str) or len(_DATE_CALL.findall(template))!=1:
        raise PermissionError("unexpected evaluator date template")
    frozen=_DATE_CALL.sub(repr(EVALUATOR_REPLAY_DATE),template)
    if "strftime_now" in frozen:
        raise PermissionError("unresolved evaluator date dependency")
    tokenizer.chat_template=frozen
    return tokenizer
