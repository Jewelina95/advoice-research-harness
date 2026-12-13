"""Local deterministic transcript review. No generative model or remote service."""

import re
from collections import Counter
from itertools import pairwise

import numpy as np


def tokens(text):
    return re.findall(r"[a-záéíóúñü]+|[\u4e00-\u9fff]", text.lower())


def replay(words):
    """Collapse immediate repeated spans, keeping a receipt of affected offsets."""
    retained, removed = [], []
    for i, word in enumerate(words):
        retained.append(word)
        for k in range(min(5, len(retained) // 2), 0, -1):
            if retained[-k:] == retained[-2 * k : -k]:
                del retained[-k:]
                removed.append(i)
                break
    return retained, removed


def review_fold(text, groups, y, fit, target):
    if set(fit) & set(target):
        raise ValueError("Reference set overlaps queries")
    result = np.zeros((len(target), 7))
    receipts = []
    profiles = {}
    for pos, idx in enumerate(target):
        group = groups[idx]
        task = group.split("|")[0]
        words = tokens(text[idx])
        trace = {"task": task, "actions": []}
        receipts.append(trace)
        if (
            task not in ("Picture Description", "Sentence Reading", "Story Recall")
            or len(words) < 5
        ):
            trace["actions"].append("insufficient_task_or_text")
            continue
        if group not in profiles:
            controls = fit[(groups[fit] == group) & (y[fit] == 0)]
            docs = [tokens(text[i]) for i in controls]
            docs = [d for d in docs if len(d) >= 5]
            profile = Counter()
            for doc in docs:
                profile.update(
                    set(pairwise(doc)) if task == "Sentence Reading" else set(doc)
                )
            profiles[group] = profile, len(docs)
        profile, n = profiles[group]
        trace["reference_n"] = n
        if n < 10:
            trace["actions"].append("insufficient_reference")
            continue
        reading = task == "Sentence Reading"
        trace["actions"].append("bigram_coverage" if reading else "token_coverage")
        core = {k for k, v in profile.items() if v >= 0.25 * n}
        if not core:
            trace["actions"].append("empty_reference")
            continue
        units = list(pairwise(words)) if reading else words
        coverage = len(set(units) & core) / len(core)
        novel = sum(k not in profile for k in units) / len(units)
        common = sum(profile[k] for k in units) / len(units) / n
        # A specific repeated-token cue triggers a more expensive span check.
        removed = []
        if len(set(words)) < len(words):
            shortened, removed = replay(words)
            trace["actions"].append("recheck_repetition")
            trace["repeat_end_offsets"] = removed
            trace["retained_tokens"] = len(shortened)
        result[pos] = [
            1,
            coverage,
            novel,
            common,
            len(removed) / len(words),
            coverage * reading,
            novel * reading,
        ]
        trace["coverage"] = coverage
    return result, receipts
