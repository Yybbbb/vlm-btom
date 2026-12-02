"""CogGym's rule for which instruction material reaches the model, and the instruction text it gives.

Copied from CogGym, evaluation/prompt_builder.py at commit c88401de8822bf27fbaff7246718b10ccfc702b7
(2026-11-11): build_instruction_content with _strip_html, _is_tutorial_module, _is_practice_narration and
_scrub_tutorial_sentences, and Experiment.instruction_modules from evaluation/experiment.py. The regular
expressions are CogGym's. CogGym's _TUT_TEXT_RE is defined but not used there and is not copied.

A module is a CogGym instruction record: id, type, text (HTML or plain text) and optionally media_url and
include_in_model_prompt; other keys are ignored.
- Only modules of type "instruction" go in: comprehension quizzes and test trials are left out.
- A module whose ID marks a tutorial, practice, demo, quiz or test trial is left out entirely, and so is a short
  module that opens by saying the tutorial or practice is finished.
- A module whose text narrates a practice trial keeps its text and loses its pictures.
- Tutorial and practice sentences are scrubbed from the text.
- Pictures from tutorial, practice or demo folders are left out.
CogGym takes the modules that precede a trial in the experiment flow, in flow order; callers pass them in that
order. CogGym also skips a picture file that does not exist; here the callers require every picture they send.
CogGym's file-type filter (SUPPORTED_MEDIA_EXTS) is not copied: every instruction picture of these tasks is a
.png, .jpg or .gif file, all of which the filter accepts, so it would keep them all.

One departure from CogGym, in marked_text: a picture byte-identical to the picture sent just before it is sent
once; the text of the module it belonged to stays in place. It is the same picture, and sending it once saves
tokens.
"""

import re

from ..config import ROOT

# _TUT_ID_RE
TUTORIAL_ID = re.compile(r"(practice|tutorial|demo|quiz|comprehension|test_trial)", re.I)
# STRONG in _is_tutorial_module: end-of-tutorial framing within the first TUTORIAL_END_WINDOW characters of a
# module shorter than TUTORIAL_END_MAX_LENGTH.
TUTORIAL_END = re.compile(
    r"(you'?ve? (now )?finished the (tutorial|practice)"
    r"|you have finished the (tutorial|practice)"
    r"|congratulations[^.!?]{0,60}(finished|complete))",
    re.I)
TUTORIAL_END_WINDOW = 120
TUTORIAL_END_MAX_LENGTH = 350
# _PRACTICE_NARR_RE
PRACTICE_NARRATION = re.compile(
    r"practice (run|trial|scenario)|practice scenario|watch the players? move a step"
    r"|the true goal was|was trying to reach|correct answer was|the answer (was|is)",
    re.I)
# _TUT_SENT_RE
TUTORIAL_SENTENCE = re.compile(
    r"[^.!?]*(practice (run|trial|scenario)s?|comprehension (question|quiz|check)s?"
    r"|finished the (tutorial|practice)|check questions|retake the quiz"
    r"|the true goal was|was trying to reach [^.!?]*therefore"
    r"|you will see a practice)[^.!?]*[.!?]",
    re.I)
# The media folder test in build_instruction_content.
TUTORIAL_FOLDER = re.compile(r"(^|/)(tutorials?|practice|demos?)(/|_)", re.I)


def plain_text(text):
    """Return text with its HTML removed, as CogGym's _strip_html does."""
    # Insert newlines when block-level tags close so paragraphs/list items don't merge
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</(p|div|li|h[1-6]|blockquote)\s*>", "\n", text, flags=re.I)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.I)
    # Strip remaining tags (block-level closers already handled above)
    text = re.sub(r"</?(p|ul|ol|li|strong|b|i|em|div|span|q|blockquote|h[1-6])[^>]*>", "", text, flags=re.I)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&nbsp;", " ").replace("&quot;", '"')
    # Collapse 3+ consecutive newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tutorial_module(module):
    """Return whether module is left out entirely, as CogGym's _is_tutorial_module decides."""
    if TUTORIAL_ID.search(str(module.get("id") or "")):
        return True
    text = str(module.get("text") or "")
    if not text:
        return False
    plain = re.sub(r"<[^>]+>", " ", text).strip()
    return bool(TUTORIAL_END.search(plain[:TUTORIAL_END_WINDOW]) and len(plain) < TUTORIAL_END_MAX_LENGTH)


def sent_modules(modules):
    """Return (module, text, media) for each of modules that CogGym's rule sends, in order.

    text is the module's plain text with tutorial and practice sentences scrubbed (CogGym sends it when it is
    not blank); media are the module's media_url entries that are sent.
    """
    sent = []
    for module in modules:
        if module["type"] != "instruction" or not module.get("include_in_model_prompt", True):
            continue
        if _tutorial_module(module):
            continue
        text = plain_text(module["text"]) if module.get("text") else ""
        narrates_practice = bool(text and PRACTICE_NARRATION.search(text))
        text = TUTORIAL_SENTENCE.sub("", text)
        media = [] if narrates_practice else [
            url for url in module.get("media_url") or [] if not TUTORIAL_FOLDER.search(str(url))]
        sent.append((module, text, media))
    return sent


def marked_text(screens):
    """Return the instruction text of screens, a list of (text, pictures), and the pictures sent, in order.

    Each screen gives its text when not blank, then a {{picture N}} mark for each of its pictures, N counting
    the pictures sent across screens, as CogGym places a module's pictures after its text. Parts are separated
    by a blank line. A picture byte-identical to the picture sent just before it is not sent again and gets no
    mark (the departure from CogGym above). Picture paths are read relative to ROOT.
    """
    parts, pictures, last = [], [], None
    for text, screen_pictures in screens:
        if text.strip():
            parts.append(text)
        for picture in screen_pictures:
            content = (ROOT / picture).read_bytes()
            if content == last:
                continue
            parts.append("{{picture %d}}" % len(pictures))
            pictures.append(picture)
            last = content
    return "\n\n".join(parts), pictures
