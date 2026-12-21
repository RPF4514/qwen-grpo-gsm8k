"""Numeric and formatting rewards. Never evaluate model output as code."""
import re
from decimal import Decimal

NUM = r'[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?'
STRICT = re.compile(r'####[ \t]+('+NUM+r')')
FINAL = re.compile(
    r'(?:(?:the\s+)?(?:final\s+)?answer(?:\s+is|:)\s*(?:therefore\s+)?|####\s*)?'
    r'(?:\\boxed\{\s*('+NUM+r')\s*\}|[$€£]?\s*('+NUM+r'))[.!]?', re.I)
MARK = re.compile(r'^(?:####|(?:the\s+)?(?:final\s+)?answer(?:\s+is|:)|\\boxed\{)', re.I)

def number(s):
    if not re.fullmatch(NUM, s.strip()):
        raise ValueError(s)
    return Decimal(s.replace(',', '').strip())

def parse(text):
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if not lines:
        return None, 0
    fmt = int(bool(STRICT.fullmatch(lines[-1])) and text.count('####') == 1)
    values = set()
    for i, line in enumerate(lines):
        if i != len(lines)-1 and not MARK.match(line):
            continue
        match = FINAL.fullmatch(line)
        if not match:
            return None, fmt
        values.add(number(match[1] or match[2]))
    return (values.pop() if len(values)==1 else None), fmt

def score(text, gold, truncated=False):
    value, fmt = parse(text) if not truncated else (None, 0)
    return int(value == number(str(gold))), fmt

def reward(text,gold,weight=0.0):
    c,f=score(text,gold)
    return c+weight*f
