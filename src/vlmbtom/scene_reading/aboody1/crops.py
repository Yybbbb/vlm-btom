"""Read unmarked candidate crops and sample complete egg-field label sets."""

import json
import math

from PIL import Image

from ...vlm.client import ordered_map
from ..pictures import crop_context
from ..sampling import draws, score_options
from .objects import EGG_LABEL, OBJECT_LABELS, OTHER_LABEL, RING_LABEL, assemble
from .scene import SIDES, invalid

# Ask about the crop centre or the field pointed to by the arrow.
EGG = "In these pictures, yellow ovals are eggs. What is at the centre of this crop?"
RING = "In these pictures, a white ring marks one egg in each field. Is a white ring drawn around the object at the centre of this crop?"
CHOICE = "The black arrow points to the chosen field. Which field does the arrow point to?"
PROMPTS = dict(egg=EGG, ring=RING, choice=CHOICE)


# The crop request resizes a square padded object to this pixel extent.
CROP_SIDE = 448
CROP_MARGIN_FRACTION = 0.5
RING_OPTIONS = ('Yes', 'No')
EGG_OPTIONS = ('An egg', 'Something else')
CHOICE_OPTIONS = ('Left', 'Right')


def classify(client, path, image, axes, objects, directory, position):
    """Save context crops and score their object labels and the arrow's field choice.

    Object i's label is the stage "object_label" at position (task and trial) with object i (from 1); the field
    choice is the stage "arrow_choice"."""
    def classify_object(item):
        """Return box and scores for indexed object item. Image and client errors propagate."""
        i, obj = item
        xs, _ = axes[obj['side']]
        cell = abs(xs[-1] - xs[0]) / (len(xs) - 1)
        crop, box = crop_context(image, obj["box"], math.ceil(cell * CROP_MARGIN_FRACTION), square=True)
        target = directory / f'{path.stem}_crop_{i}.png'
        crop.resize((CROP_SIDE, CROP_SIDE), Image.Resampling.BICUBIC).save(target)
        question, options = (RING, list(RING_OPTIONS)) if obj['closed'] else (EGG, list(EGG_OPTIONS))
        result = score_options(client, question, options, target, coverage=True,
                               position=dict(position, stage="object_label", object=i))
        return dict(box=box, **result)

    scores = ordered_map(client, classify_object, enumerate(objects, 1))
    choice = score_options(client, CHOICE, list(CHOICE_OPTIONS), path, coverage=True,
                           position=dict(position, stage="arrow_choice"))
    return dict(objects=scores, choice=choice['probabilities'], choice_covered=choice['covered'])


def samples(scores):
    """Yield complete label and field samples with their seed and joint log probability."""
    distributions = [item['probabilities'] for item in scores['objects']] + [scores['choice']]
    for seed, indices in draws(distributions):
        labels = {}
        logs = []
        for i, item in enumerate(scores['objects'], 1):
            probabilities = item['probabilities']
            index = indices[i - 1]
            logs.append(math.log(probabilities[index]))
            positive = RING_LABEL if item['options'][0] == RING_OPTIONS[0] else EGG_LABEL
            labels[str(i)] = positive if index == 0 else OTHER_LABEL
        index = indices[-1]
        logs.append(math.log(scores['choice'][index]))
        reply = dict(labels=labels, choice=SIDES[index])
        yield dict(scene=reply, raw=json.dumps(reply), reason=None, seed=seed, log_probability=math.fsum(logs))


def refine(selected, objects, reconstruction):
    """Refine a selected scored reading using detected objects and picture reconstruction.

    Return the final scene, its error and the ordered single-label changes.
    """
    answer = json.loads(selected['raw'])
    labels = answer['labels']
    scene = selected['scene']
    error = selected['error']
    changes = []
    while True:
        best_error = error
        change = None
        for number in range(1, len(objects) + 1):
            key = str(number)
            for label in OBJECT_LABELS:
                if labels[key] == label:
                    continue
                trial = dict(answer, labels={**labels, key: label})
                try:
                    candidate = assemble(trial, objects)
                except ValueError:
                    continue
                if invalid(candidate, reconstruction.axes):
                    continue
                score = reconstruction.error(candidate)
                if score < best_error:
                    best_error = score
                    best_scene = candidate
                    change = dict(candidate=number, old=labels[key], new=label,
                                  before=error, after=score)
        if change is None:
            return scene, error, changes
        changes.append(change)
        labels[str(change['candidate'])] = change['new']
        scene = best_scene
        error = best_error
