"""Read full-frame panel text and prepare player and held-box crops."""

from PIL import Image

from vlmbtom.vlm.client import MAX_OUTPUT_TOKENS

PANEL = 'The panel to the right of the grid shows "time left:" with a number below it and "result:" with a word below it, or nothing below it. It may also show one other line of text. Reply as JSON: {"time_left": int, "result": str or null, "other": str or null}'
HELD_BOX = "Does the black square in this image have a blue outline?"

# Square request resolution for player and box crops.
CROP_SIZE = (320, 320)
# Reply room for the panel's JSON: the service's maximum.
PANEL_JSON_TOKENS = MAX_OUTPUT_TOKENS


def save_crop(image, path):
    """Resize the PIL image to the prompt resolution and save it to path. Return None."""
    image.resize(CROP_SIZE, Image.Resampling.BICUBIC).save(path)


def rectangle(lines, cell):
    """Return pixel crop bounds for cell using column and row boundaries in lines."""
    columns, rows = lines
    column, row = cell
    return tuple(
        round(edge) for edge in (columns[column], rows[row], columns[column + 1], rows[row + 1])
    )


def _schema_error(reply):
    """Return the first missing or ill-typed field in reply, or None if all are valid."""
    if not isinstance(reply, dict) or type(reply.get("time_left")) is not int:
        return "expected an integer time_left"
    for field in ("result", "other"):
        if field not in reply or not isinstance(reply[field], (str, type(None))):
            return f"expected text or null for {field}"
    return None


def read_panel(client, path):
    """Read panel text from path with client. Return normalized fields and any failure reason."""
    reply, reason = client.read_json(PANEL, path, max_tokens=PANEL_JSON_TOKENS)
    reason = reason or _schema_error(reply)
    if reason:
        return dict(time_left=None, result=None, held=[], other=None), reason
    return (
        dict(
            time_left=reply["time_left"],
            result=(reply["result"] or "").strip().upper() or None,
            held=[],
            other=(reply["other"] or "").strip() or None,
        ),
        None,
    )
