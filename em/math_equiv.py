# MATH answer grading. Faithful port of Hendrycks et al. math_equivalence.py:
# string-match on \boxed answers is wrong (1/2 vs \frac{1}{2} vs 0.5), and a
# naive \boxed{[^{}]*} regex breaks on nested braces like \boxed{\frac{1}{2}}.
# last_boxed_only_string does proper brace matching; is_equiv normalises LaTeX.


def last_boxed_only_string(s):
    idx = s.rfind("\\boxed")
    if idx < 0:
        idx = s.rfind("\\fbox")
        if idx < 0:
            return None
    i, depth, close = idx, 0, None
    while i < len(s):
        if s[i] == "{": depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0: close = i; break
        i += 1
    return s[idx:close + 1] if close is not None else None


def remove_boxed(s):
    if s is None: return None
    for left in ("\\boxed{", "\\fbox{"):
        if s.startswith(left) and s.endswith("}"):
            return s[len(left):-1]
    if s.startswith("\\boxed "):
        return s[len("\\boxed "):]
    return None


def _fix_fracs(string):
    parts = string.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if not sub: return string
        if sub[0] == "{":
            out += sub
        else:
            if len(sub) < 2: return string
            a, b, rest = sub[0], sub[1], sub[2:]
            if b != "{":
                out += "{" + a + "}{" + b + "}" + rest
            else:
                out += "{" + a + "}" + b + rest
    return out


def _fix_a_slash_b(string):
    p = string.split("/")
    if len(p) != 2: return string
    try:
        a, b = int(p[0]), int(p[1])
        if string != f"{a}/{b}": return string
        return "\\frac{" + str(a) + "}{" + str(b) + "}"
    except ValueError:
        return string


def _remove_right_units(string):
    if "\\text{ " in string:
        sp = string.split("\\text{ ")
        return sp[0] if len(sp) == 2 else string
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string: return string
    parts = string.split("\\sqrt")
    out = parts[0]
    for sub in parts[1:]:
        out += ("\\sqrt{" + sub[0] + "}" + sub[1:]) if sub and sub[0] != "{" \
            else "\\sqrt" + sub
    return out


def _strip(string):
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string: return string
    if string[0] == ".": string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string).replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5": string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


def is_equiv(a, b):
    if a is None or b is None: return a is None and b is None
    try:
        return _strip(a) == _strip(b)
    except Exception:
        return a == b


def gold_from_solution(solution):
    return remove_boxed(last_boxed_only_string(solution))


def pred_from_output(text):
    return remove_boxed(last_boxed_only_string(text))
