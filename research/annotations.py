from collections import Counter, defaultdict
import hashlib
import json
import math
import re

import numpy as np

SPECS = {
    'train': dict(filename='train_balanced_questions.json', prefix='train100', questions=943000, images=72140,
                  source_sha256='c600b8301c67ee3eac1b4b9af8a35f776589f045f245fd5b15c50c97fa244d6b',
                  question_ids_sha256='72a64aea2f5af18b1e4561f0382f00a42f965a958dd88e6f8eaa3d80d348e339',
                  image_ids_sha256='7b463a2eb549fc363c338fb0e818e980ed33cd5e3eed66333d9c2b45dd2d56d6'),
    'validation': dict(filename='val_balanced_questions.json', prefix='validation', questions=132062, images=10234,
                       spatial_questions=42762, spatial_images=7644, unknown_answers=18,
                       source_sha256='2f675643c0cfffe0485dbae0c0c0dfc16b547443309a98544502bc1ae87c0779',
                       question_ids_sha256='d07f53b5e41efb0cbb6c4be55b46c3c50e11f8c3235ee06ae4406387abcdc4a9',
                       image_ids_sha256='2f869d9ba70c19fbe5ade9eb7466d46d67f5eb05ca4a8a557c27580d46b4906f',
                       spatial_ids_sha256='34641b0e51868b0b051adbf976b358a4489dafe123563d44fb701540e323f6ff'),
    'testdev': dict(filename='testdev_balanced_questions.json', prefix='test', questions=12578, images=398,
                    spatial_questions=2485, spatial_images=356, unknown_answers=2,
                    source_sha256='14039069c0b3c797c7aa9bcd5f4c2aa4b5976e02c0b6773e1a584d942a03a318',
                    question_ids_sha256='aecdc1ff3a00a4be1459526cf0924b2d47cff6774f5dffa8ffac908c3864557e',
                    image_ids_sha256='c69a346c52a887c2ebb10caccb058236652f23ab615f978aea6e4883c93448ee',
                    spatial_ids_sha256='46d421e8b7844f59df7bccae1ce74a2c5a3503afcd4de948354b661a75895db2'),
}


RELATIONS = {'to the left of', 'to the right of', 'above', 'below'}


POSITION_OPS = {'filter hposition', 'verify hposition', 'choose hposition',
                'filter vposition', 'verify vposition', 'choose vposition'}


def spatial_tags(question):
    tags = set()
    for step in question.get('semantic', []):
        op = step.get('operation', '').strip().lower()
        arg = step.get('argument', '').strip().lower()
        if op in {'relate', 'verify rel', 'choose rel'}:
            fields = [x.strip() for x in arg.split(',')]
            if len(fields) < 3:
                raise ValueError(f'Unexpected relation argument: {arg!r}')
            predicates = {x.strip() for x in fields[1].split('|')}
            tags.update(predicates & RELATIONS)
        if op in POSITION_OPS:
            tags.add('absolute_position')
        if op == 'query' and arg in {'hposition', 'vposition'}:
            tags.add('absolute_position')
    return tags

SCENE_SHA256 = 'db9de9f9ec49336e85b02d4e3b8588ccc8f72365e6d60839344c294c093bc00b'


COORDINATE_SCALE = 1000


QA_PROMPT = ("Answer the question about the image with only a short answer "
             "(one word or a short phrase). Do not explain.\nQuestion: {question}\nAnswer:")


GROUNDING_PROMPT = (
    "Locate the object referred to by the marked phrase in this question. "
    "Use the full question as context; do not answer the question.\n"
    "Question: {marked_question}\n"
    "Marked phrase: {mention}\n"
    "Return only a JSON array with one object containing bbox_2d and label. "
    "bbox_2d must be [x_min, y_min, x_max, y_max], with integer coordinates "
    "normalized to 0-1000 relative to the whole image. "
    "Use the marked phrase as label."
)


WEAK_REFERENTS = {
    'he', 'she', 'it', 'they', 'him', 'her', 'them', 'his', 'hers', 'its',
    'their', 'theirs', 'this', 'that', 'these', 'those', 'one', 'ones',
    'something', 'anything', 'everything', 'nothing', 'someone', 'somebody',
    'anyone', 'anybody', 'everyone', 'everybody', 'what', 'which', 'who',
}


def parse_span(question, span):
    if not isinstance(span, str) or re.fullmatch(r'\d+(?::\d+)?', span) is None:
        return None
    fields = span.split(':')
    start = int(fields[0])
    stop = int(fields[1]) if len(fields) == 2 else start + 1
    words = list(re.finditer(r'\S+', question))
    if not 0 <= start < stop <= len(words):
        return None
    begin, end = words[start].start(), words[stop - 1].end()
    return dict(word_span=[start, stop], character_span=[begin, end],
                mention=question[begin:end])


def normalized_box(graph, obj):
    try:
        width, height = float(graph['width']), float(graph['height'])
        x, y, w, h = [float(obj[key]) for key in ('x', 'y', 'w', 'h')]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(v) for v in (width, height, x, y, w, h)):
        return None
    if min(width, height, w, h) <= 0:
        return None
    result = [max(0., min(1., x / width)), max(0., min(1., y / height)),
              max(0., min(1., (x + w) / width)), max(0., min(1., (y + h) / height))]
    return result if result[2] > result[0] and result[3] > result[1] else None


def quantize_box(box):
    if box is None:
        return None
    result = [int(math.floor(v * COORDINATE_SCALE + .5)) for v in box]
    if not (all(0 <= v <= COORDINATE_SCALE for v in result)
            and result[2] > result[0] and result[3] > result[1]):
        return None
    return result


def rank_key(qid, seed, split):
    return hashlib.sha256(f'qwen-grounding-v1:{seed}:{split}:{qid}'.encode()).digest(), qid


def make_messages(prompt, completion, image_path):
    return [dict(role='user', content=[dict(type='image', image=image_path), dict(type='text', text=prompt)]),
            dict(role='assistant', content=[dict(type='text', text=completion)])]


def grounding_rows(record, graph, max_groundings=1, seed=17):
    candidates, skips, by_text = [], Counter(), defaultdict(set)
    annotations = record['question_annotations']
    if graph.get('geometry_valid', True) is not True:
        return [], Counter(unverified_image_geometry=len(annotations))
    for span, object_id in annotations.items():
        parsed = parse_span(record['question'], span)
        if parsed is None:
            skips['malformed_span'] += 1
            continue
        normalized = ' '.join(re.findall(r"\w+", parsed['mention'].lower()))
        by_text[normalized].add(str(object_id))
        candidates.append((span, str(object_id), parsed, normalized))
    eligible = []
    for span, oid, parsed, normalized in candidates:
        words = normalized.split()
        meaningful = [w for w in words if w not in {'the', 'a', 'an'}]
        if not meaningful or all(w in WEAK_REFERENTS for w in meaningful):
            skips['weak_referent'] += 1
            continue
        if len(by_text[normalized]) != 1:
            skips['conflicting_repeated_referent'] += 1
            continue
        if oid not in graph['boxes']:
            skips['unresolved_object_id'] += 1
            continue
        real_box = graph['boxes'][oid]
        if real_box is None:
            skips['invalid_box'] += 1
            continue
        box = quantize_box(real_box)
        if box is None:
            skips['quantization_collapsed_box'] += 1
            continue
        begin, end = parsed['character_span']
        marked = record['question'][:begin] + '<referent>' + record['question'][begin:end] + '</referent>' + record['question'][end:]
        prompt = GROUNDING_PROMPT.format(marked_question=marked, mention=parsed['mention'])
        target = [dict(bbox_2d=box, label=parsed['mention'])]
        completion = json.dumps(target, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        eligible.append(dict(sample_id=f"train:grounding:{record['qid']}:{span}", task='grounding', split='train',
                             qid=record['qid'], image_id=record['image_id'], image_path=record['image_path'],
                             question=record['question'], prompt=prompt, completion=completion,
                             messages=make_messages(prompt, completion, record['image_path']),
                             grounding=dict(annotation_source='annotations.question', annotated_span=span,
                                            object_id=oid, **parsed, bbox_normalized=real_box, bbox_2d=box)))

    unique = {}
    for row in sorted(eligible, key=lambda row: (row['grounding']['character_span'], row['sample_id'])):
        oid = row['grounding']['object_id']
        if oid in unique:
            skips['duplicate_object_mention'] += 1
        else:
            unique[oid] = row
    ranked = sorted(unique.values(), key=lambda row: rank_key(row['sample_id'], seed, 'grounding'))
    skips['per_question_cap'] += max(0, len(ranked) - max_groundings)
    rows = sorted(ranked[:max_groundings], key=lambda row: row['grounding']['character_span'])
    if len(rows) + sum(skips.values()) != len(annotations):
        raise ValueError('Grounding exclusion accounting differs')
    return rows, skips

def mention_tokens(question, span, offsets, special_mask):
    if not isinstance(span, str) or re.fullmatch(r'\d+(?::\d+)?', span) is None:
        return None, 'malformed_span'
    parts = span.split(':')
    start, stop = int(parts[0]), int(parts[1]) if len(parts) == 2 else int(parts[0]) + 1
    words = list(re.finditer(r'\S+', question))
    if not 0 <= start < stop <= len(words):
        return None, 'malformed_span'
    begin, end = words[start].start(), words[stop - 1].end()
    positions = [i for i, ((left, right), special) in enumerate(zip(offsets, special_mask))
                 if not special and right > left and right > begin and left < end]
    if not positions:
        return None, 'empty_token_alignment'
    covered = np.zeros(end - begin, dtype=np.bool_)
    for position in positions:
        left, right = offsets[position]
        covered[max(begin, left) - begin:min(end, right) - begin] = True
    if any(not covered[i] and not char.isspace() for i, char in enumerate(question[begin:end])):
        return None, 'truncated_or_incomplete_mention'
    return (positions, [begin, end]), None
