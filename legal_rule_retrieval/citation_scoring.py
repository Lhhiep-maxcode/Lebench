"""Score legal citations at the level of detail present in each gold label."""

import re
import unicodedata


def _fold(value):
    value = unicodedata.normalize('NFKD', value.casefold().replace('đ', 'd'))
    return ''.join(char for char in value if not unicodedata.combining(char))


def citation_key(value):
    """Return (optional article, document, optional trailing year)."""
    if not isinstance(value, str):
        return None
    text = _fold(value.strip())
    article = re.search(r'\bdieu\s+(\d+[a-z]?)\b', text)
    tail = text[article.end():] if article else text
    year = re.search(r'\b((?:19|20)\d{2})\s*$', tail)
    document = tail[:year.start()] if year else tail
    document = re.sub(r'^\s*(?:cua|tai|theo)\b', '', document)
    document = re.sub(r'\b(?:so|nam)\b', ' ', document)
    document = re.sub(r'[^a-z0-9]+', ' ', document).strip()
    if not document:
        return None
    return article.group(1) if article else None, document, year.group(1) if year else None


def _matches(predicted, gold):
    return (predicted is not None and predicted[1] == gold[1] and
            (gold[0] is None or predicted[0] == gold[0]) and
            (gold[2] is None or predicted[2] == gold[2]))


def _document_score(submitted, expected_answer):
    """Score unique documents; a missing gold year matches any submitted year."""
    gold_by_document = {}
    for item in expected_answer:
        key = citation_key(item)
        if key is not None:
            gold_by_document.setdefault(key[1], set()).add(key[2])
    gold = []
    for document, years in gold_by_document.items():
        gold.extend((document, year) for year in years if year is not None)
        if years == {None}:
            gold.append((document, None))

    predicted, seen = [], set()
    for item in submitted:
        key = citation_key(item)
        document_key = key[1:] if key is not None else None
        canonical = document_key if document_key is not None else ('invalid', item)
        if canonical not in seen:
            seen.add(canonical)
            predicted.append((item, document_key))

    edges = [[i for i, target in enumerate(gold)
              if key is not None and key[0] == target[0] and
              (target[1] is None or key[1] == target[1])]
             for _, key in predicted]
    matched_gold = {}

    def match(prediction_index, visited):
        for gold_index in sorted(edges[prediction_index],
                                 key=lambda i: gold[i][1] is None):
            if gold_index in visited:
                continue
            visited.add(gold_index)
            if gold_index not in matched_gold or match(matched_gold[gold_index], visited):
                matched_gold[gold_index] = prediction_index
                return True
        return False

    for index in sorted(range(len(predicted)), key=lambda i: (len(edges[i]), i)):
        match(index, set())
    matched = set(matched_gold.values())
    correct_answers = [item for i, (item, _) in enumerate(predicted) if i in matched]
    incorrect_answers = [item for i, (item, _) in enumerate(predicted) if i not in matched]
    correct, scored = len(correct_answers), bool(gold)
    precision = correct / len(predicted) if predicted else (1.0 if not gold else 0.0)
    recall = correct / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'scored': scored, 'correct_answers': correct_answers,
            'incorrect_answers': incorrect_answers, 'true_positives': correct,
            'predicted_count': len(predicted), 'gold_count': len(gold),
            'precision': precision if scored else None,
            'recall': recall if scored else None, 'f1': f1 if scored else None}


def score_submission(rule_ids, expected_answer):
    """Match each prediction to at most one gold label, using gold's present fields."""
    if (not isinstance(rule_ids, list) or len(rule_ids) > 100 or
            any(not isinstance(item, str) for item in rule_ids)):
        raise ValueError('rule_ids must be a list of at most 100 citation strings')
    if not isinstance(expected_answer, list) or any(not isinstance(x, str) for x in expected_answer):
        raise ValueError('expected_answer must be a list of citation strings')
    submitted = list(dict.fromkeys(x.strip() for x in rule_ids if x.strip()))
    gold = list(dict.fromkeys(key for item in expected_answer
                              if (key := citation_key(item)) is not None))
    ignored = sum(citation_key(item) is None for item in expected_answer)
    predicted, seen_predictions = [], set()
    for item in submitted:
        key = citation_key(item)
        canonical = key if key is not None else ('invalid', item)
        if canonical in seen_predictions:
            continue
        seen_predictions.add(canonical)
        predicted.append((item, key))

    edges = [[index for index, target in enumerate(gold) if _matches(key, target)]
             for _, key in predicted]
    matched_gold = {}

    def match(prediction_index, visited):
        for gold_index in sorted(edges[prediction_index],
                                 key=lambda i: -(gold[i][0] is not None) - (gold[i][2] is not None)):
            if gold_index in visited:
                continue
            visited.add(gold_index)
            if gold_index not in matched_gold or match(matched_gold[gold_index], visited):
                matched_gold[gold_index] = prediction_index
                return True
        return False

    for index in sorted(range(len(predicted)), key=lambda i: (len(edges[i]), i)):
        match(index, set())
    matched_predictions = set(matched_gold.values())
    correct_answers = [item for i, (item, _) in enumerate(predicted)
                       if i in matched_predictions]
    incorrect_answers = [item for i, (item, _) in enumerate(predicted)
                         if i not in matched_predictions]
    correct = len(correct_answers)
    scored = bool(gold)
    precision = correct / len(predicted) if predicted else (1.0 if not gold else 0.0)
    recall = correct / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'submitted_rule_ids': submitted, 'scored': scored,
            'correct_answers': correct_answers, 'incorrect_answers': incorrect_answers,
            'ignored_expected_count': ignored, 'true_positives': correct,
            'predicted_count': len(predicted), 'gold_count': len(gold),
            'precision': precision if scored else None,
            'recall': recall if scored else None, 'f1': f1 if scored else None,
            'document_metrics': _document_score(submitted, expected_answer)}
