import re
from fractions import Fraction


def math_hard_data_process(dataset):
    processed = []
    for i, item in enumerate(dataset):
        processed.append({
            "id": str(item.get("id", i)),
            "task": item.get("question") or item.get("problem", ""),
            "answer": str(item.get("answer", "")).strip(),
        })
    return processed


def _extract_boxed(text: str):
    if not text or "boxed" not in text:
        return None
    idx = text.rfind("\\boxed")
    if idx == -1:
        idx = text.rfind("boxed")
    sub = text[idx:]
    brace = sub.find("{")
    if brace == -1:
        return None
    depth = 0
    buf = []
    for ch in sub[brace:]:
        if ch == "{":
            depth += 1
            if depth > 1:
                buf.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(buf).strip()
            buf.append(ch)
        else:
            buf.append(ch)
    return None


def _normalize_math(s: str) -> str:
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Normalize shorthand fractions like \frac{270}7 or \frac12 -> \frac{270}{7}
    s = re.sub(r"\\frac\{([^}]+)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{([^}]+)\}", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    # Strip trailing unit words / degree signs
    s = re.sub(r"(?:degrees?|deg|\^\\circ|°)\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _to_number(s: str):
    s = _normalize_math(s).replace(",", "")
    if not s:
        return None
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except ZeroDivisionError:
            return None
    try:
        if "/" in s and re.fullmatch(r"-?\d+/-?\d+", s):
            return float(Fraction(s))
        return float(s)
    except Exception:
        return None


def math_hard_get_predict(pred_str: str) -> str:
    if not pred_str:
        return ""
    boxed = _extract_boxed(pred_str)
    if boxed is not None:
        return boxed
    for pat in [
        r"(?:the\s+answer\s+is|final\s+answer\s*(?:is|:))\s*[:\-]?\s*\$?([^\n.$]+)\$?",
        r"####\s*([^\n]+)",
    ]:
        m = re.findall(pat, pred_str, flags=re.IGNORECASE)
        if m:
            return m[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", pred_str.replace(",", ""))
    return nums[-1] if nums else pred_str.strip().splitlines()[-1].strip()


def math_hard_is_correct(pred_raw: str, ground_truth: str) -> bool:
    pred = math_hard_get_predict(pred_raw)
    np_ = _normalize_math(pred)
    nt_ = _normalize_math(ground_truth)
    if not np_ or not nt_:
        return False
    if np_.lower() == nt_.lower():
        return True
    vp, vt = _to_number(np_), _to_number(nt_)
    if vp is not None and vt is not None:
        return abs(vp - vt) < 1e-4
    return False
