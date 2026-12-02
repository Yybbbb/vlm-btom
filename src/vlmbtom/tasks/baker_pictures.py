"""Draw Baker stimuli in memory."""
from functools import lru_cache
from vlmbtom.config import BAKER_CAMPUS_SOURCE, require_source

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SPRITES = BAKER_CAMPUS_SOURCE / "data/img"
SCALE = 48
SPRITE_WIDTH = .91
SPRITE_HEIGHT = .59
QUESTION_FONT_SIZE = 27
PATH_OFFSET = .05
ARROW_TIP_OFFSET = .075
ARROW_LENGTH = .15
ARROW_HALF_WIDTH = .09
PATH_WIDTH = 4
PANEL_HEIGHT = 48
PANEL_FONT_SIZE = 26
SHADOW_SCALE = .5
SHADOW_OFFSET = 25.5
STILL_PITCH = 112
CONFIGURATION_PITCH = 48
HALL_COLUMNS = 6
HALL_ROWS = 5
WALL_WIDTH = 3
CONFIGURATION_WALL_WIDTH = 2
CART_FONT_SIZE = 30
RETURN_PATH_OFFSET = .18
FACE_RADIUS = .3
PATH_COLOR = (84, 170, 255)
FACE_COLOR = (255, 90, 0)
PARKING_COLOR = (242, 242, 0)
PLAY_LABEL_COLOR = (0, 204, 0)
EYE_OFFSETS = (-12, 12)
EYE_HALF_WIDTH = 4
EYE_TOP, EYE_BOTTOM = -10, -2
ENTRANCE_DASH_SPACING = 6
ENTRANCE_DASH_LENGTH = 12
# Tolerance for contacts on rectangle boundaries in the visibility test.
CONTACT_TOLERANCE = 1e-12


@lru_cache
def _sprite(name):
    """Read a source PNG by name and return the display-sized RGBA sprite."""
    return Image.open(require_source(SPRITES / name, "Baker campus sprite")).convert("RGBA").resize(
        (round(SPRITE_WIDTH*SCALE), round(SPRITE_HEIGHT*SCALE)), Image.Resampling.LANCZOS)


def occluded(observer, x, y, buildings):
    """Return a Boolean mask of rays from observer to targets (x, y) touching buildings.

    Buildings are (column, row, width, height) rectangles. Incompatible target
    array shapes or malformed rectangles raise ValueError.
    """
    ox, oy = observer
    dx = x - ox
    dy = y - oy
    blocked = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    for bx, by, width, height in buildings:
        left, bottom = bx - .5, by - .5
        overlaps = ((np.minimum(ox, x) <= left + width) & (np.maximum(ox, x) >= left)
                    & (np.minimum(oy, y) <= bottom + height) & (np.maximum(oy, y) >= bottom))
        cross = (left + width / 2 - ox) * dy - (bottom + height / 2 - oy) * dx
        blocked |= overlaps & (abs(cross) <= width / 2 * abs(dy) + height / 2 * abs(dx) + CONTACT_TOLERANCE)
    return blocked


def shadow_rgb(color):
    """Apply the display shadow to one RGB value or an array of pixels."""
    return np.rint(SHADOW_SCALE * np.asarray(color) + SHADOW_OFFSET)


@lru_cache(maxsize=128)
def shadow_mask(size, buildings, observer):
    """Return the shaded pixel mask for grid size, building rectangles and observer cell."""
    w, h = size
    y, x = np.ogrid[:(h+1)*SCALE, :(w+1)*SCALE]
    x = (x + .5) / SCALE
    y = h + 1 - (y + .5) / SCALE
    inside = (x >= .5) & (x <= w+.5) & (y >= .5) & (y <= h+.5)
    blocked = occluded(observer, x, y, buildings)
    return inside & blocked


def _truck_picture(scene, frame, question, eating=None, *, unknown=None, shade=True, panel=True):
    """Draw scene at zero-based frame, using question styling when requested.

    eating overrides the displayed face when supplied. unknown is a truck role drawn as a red "?"
    instead of its truck. shade applies the student's view shading. panel adds the play label under
    the map (never in question styling). Return the RGB picture.
    Raise KeyError for missing scene fields and IndexError for an unusable path."""
    size = tuple(scene["size"])
    w,h = size
    im = Image.new("RGB", ((w+1)*SCALE,(h+1)*SCALE), "black")
    draw = ImageDraw.Draw(im)
    def point(x,y):
        """Return raster coordinates for grid position (x, y)."""
        return round(x*SCALE), round(im.height-y*SCALE)
    def box(x,y,width,height,color):
        """Fill width by height cells from (x, y) with color and return None."""
        draw.rectangle([point(x-.5,y+height-.5),point(x+width-.5,y-.5)],fill=color,outline="black")
    def paste(name,loc):
        """Paste sprite name at cell loc and return None."""
        img = _sprite(name)
        x,y = point(*loc)
        im.paste(img,(x-img.width//2,y-img.height//2),img)
    box(1,1,w,h,"white")
    for spot in scene["parking_spots"]:
        box(*spot,1,1,PARKING_COLOR)
    goals = [truck["cell"] for truck in scene["trucks"]]
    if question:
        goals = [goals[0], scene["parking_spots"][1], None]
    for role, loc in enumerate(goals):
        if loc and (question and role == 1 or role == unknown):
            draw.text(point(*loc),"?",anchor="mm",font=ImageFont.load_default(size=QUESTION_FONT_SIZE),
                      fill="red",stroke_width=1,stroke_fill="red")
        elif loc:
            paste(f"truck_{'klm'[role]}.png",loc)
    buildings = tuple(tuple(b["origin"] + b["size"]) for b in scene["buildings"])
    for building in buildings:
        box(*building,"black")
    path = np.array(scene["path"][:frame+1])
    offset = np.zeros(2)
    previous = (0,0)
    vertices = []
    for loc,direction in zip(path,np.diff(path,axis=0)):
        movement = tuple(direction)
        new = direction[::-1]*PATH_OFFSET if direction.any() else offset
        vertex = loc + new
        if direction.any():
            if movement != previous:
                vertex += offset
            normal = direction[::-1]*[-1,1]
            tip = vertex+ARROW_TIP_OFFSET*direction
            base = tip-ARROW_LENGTH*direction
            draw.polygon([point(*tip),point(*(base+ARROW_HALF_WIDTH*normal)),point(*(base-ARROW_HALF_WIDTH*normal))], fill="black")
        vertices.append(point(*vertex))
        previous = movement
        offset = new
    pos = path[-1]
    if vertices:
        draw.line(vertices+[point(*(pos+offset))],fill="black",width=PATH_WIDTH)
    eat = (question or frame == len(scene["path"])-1) and pos.tolist() in goals
    if eating is not None:
        eat = eating
    paste("agent1_eat.png" if eat else "agent1.png",pos)
    pixels = np.array(im)
    if shade:
        mask = shadow_mask(size, buildings, tuple(pos))
        pixels[mask] = shadow_rgb(pixels[mask])
    if not panel:
        return Image.fromarray(pixels)
    display = Image.new("RGB", (im.width, im.height + PANEL_HEIGHT), "white")
    display.paste(Image.fromarray(pixels))
    if not question:
        final = frame == len(scene["path"]) - 1
        ImageDraw.Draw(display).text(
            (im.width // 2, im.height + PANEL_HEIGHT // 2), "Pause" if final else "Play: click to see next step",
            fill="red" if final else PLAY_LABEL_COLOR, anchor="mm", font=ImageFont.load_default(size=PANEL_FONT_SIZE))
    return display


def truck_step(scene, frame, *, eating=None):
    """Draw scene at path index frame with explicit face state eating, or the display rule if None.

    Return an RGB image. Raise IndexError for a frame outside the path."""
    if not 0 <= frame < len(scene["path"]):
        raise IndexError("Frame outside campus path")
    return _truck_picture(scene, frame, False, eating)


# The familiarization figure of run_experiment.m: 661 by 501 pixels, with MATLAB's default axes
# at these figure fractions (left, bottom, width, height) showing data 0 to size + 1 on both axes.
FIGURE_SIZE = (661, 501)
FIGURE_AXES = (.13, .11, .775, .815)
POINTS_TO_PIXELS = 96 / 72
LABEL_POINTS = 20
LABEL_BOTTOM, LABEL_HEIGHT = 10, 30
LABEL_COLORS = {"Play: click to see next step": (0, 204, 0), "Pause": (255, 0, 0)}
ARROW_HEAD = 10


def familiarization_picture(scene, frame, *, shade, unknown=None, label=None, annotations=()):
    """Draw scene at path index frame on the familiarization figure, with its click label and annotations.

    The map is the campus drawing above (square cells). label is the click label at the figure bottom.
    annotations follow MATLAB's annotation in figure fractions: dicts with kind (textarrow, textbox or
    line), x and y (tail then head) or box (left, bottom, width, height), text, points and bold.
    Return the RGB picture.
    """
    w, h = scene["size"]
    left, bottom, across, up = FIGURE_AXES
    width, height = round((w + 1) * SCALE / across), round((h + 1) * SCALE / up)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(_truck_picture(scene, frame, False, unknown=unknown, shade=shade, panel=False),
                 (round(left * width), round((1 - bottom - up) * height)))
    draw = ImageDraw.Draw(canvas)
    zoom = height / FIGURE_SIZE[1]

    def pixel(fx, fy):
        return fx * width, (1 - fy) * height

    def font(points):
        return ImageFont.load_default(size=round(points * POINTS_TO_PIXELS * zoom))

    for note in annotations:
        bold = dict(stroke_width=1, stroke_fill="black") if note.get("bold") else {}
        if note["kind"] == "textbox":
            x, y, _, box_height = note["box"]
            draw.multiline_text(pixel(x, y + box_height), note["text"], fill="black", font=font(note["points"]), **bold)
            continue
        tail, head = pixel(note["x"][0], note["y"][0]), pixel(note["x"][1], note["y"][1])
        draw.line([tail, head], fill="black", width=1)
        if note["kind"] == "line":
            continue
        direction = np.subtract(head, tail) / np.hypot(*np.subtract(head, tail))
        normal = direction[::-1] * [-1, 1]
        base = np.subtract(head, ARROW_HEAD * zoom * direction)
        draw.polygon([tuple(head), tuple(base + ARROW_HEAD * zoom / 3 * normal), tuple(base - ARROW_HEAD * zoom / 3 * normal)],
                     fill="black")
        text_font = font(note["points"])
        box = draw.multiline_textbbox((0, 0), note["text"], font=text_font, align="center")
        text_width, text_height = box[2] - box[0], box[3] - box[1]
        # A text arrow's string is centred on its tail.
        draw.multiline_text((tail[0] - text_width / 2, tail[1] - text_height / 2), note["text"], fill="black",
                            font=text_font, align="center")
    if label:
        centre = (width / 2, height - (LABEL_BOTTOM + LABEL_HEIGHT / 2) * zoom)
        draw.text(centre, label, fill=LABEL_COLORS[label], anchor="mm", font=font(LABEL_POINTS))
    return canvas


def truck_question(scene):
    """Return the RGB question image for campus truth scene at its initial position."""
    return _truck_picture(scene, 0, True)


def hall_still(scene):
    """Return the RGB food-hall still for truth scene, including its path."""
    return _hall_picture(scene, scene["path"], None)


def hall_configuration(layout, configuration):
    """Return the RGB response map for hall layout and spot-to-letter configuration."""
    return _hall_picture(layout, (), configuration)


def _hall_picture(layout, path, configuration):
    """Return an RGB hall map for layout, model-cell path and optional cart configuration."""
    pitch = STILL_PITCH if path else CONFIGURATION_PITCH
    pad = pitch // 4
    image = Image.new("RGB", (HALL_COLUMNS * pitch + 2 * pad, HALL_ROWS * pitch + 2 * pad), "white")
    draw = ImageDraw.Draw(image)
    def center(state):
        """Return pixel coordinates of the centre of model cell state."""
        x, y = layout["cell_coordinates"][str(state)]
        return pad + pitch * x + pitch // 2, pad + pitch * y + pitch // 2
    half = pitch // 2
    width = WALL_WIDTH if path else CONFIGURATION_WALL_WIDTH
    for state in [*layout["corridor"], *sum(layout["hallways"].values(), [])]:
        x, y = center(state)
        draw.rectangle((x-half, y-half, x+half, y+half), outline="black", width=width)
    x, y = center(layout["entrance"])
    edge = y + half
    draw.rectangle((x-half+width, edge-width+1, x+half-width, edge), fill="white")
    for start in range(x-half+width, x+half-width, pitch//ENTRANCE_DASH_SPACING):
        draw.line((start, edge, start+pitch//ENTRANCE_DASH_LENGTH, edge), fill="black", width=width)
    draw.text((x, edge+4), "Entrance", anchor="mt", fill="black", font=ImageFont.load_default(size=pitch//5))
    if configuration:
        for spot, letter in configuration.items():
            draw.text(center(layout["cart_spots"][spot]), letter, anchor="mm", fill="black", font=ImageFont.load_default(size=CART_FONT_SIZE))
    if path:
        previous = None
        offset = 0
        points = [center(path[0])]
        for start, end in zip(path, path[1:]):
            x, y = center(start)
            u, v = center(end)
            direction = (u-x, v-y)
            if previous == (-direction[0], -direction[1]):
                offset += pitch * RETURN_PATH_OFFSET
            elif previous != direction:
                offset = 0
            if direction[0]:
                points.extend([(x, y-offset), (u, v-offset)])
            else:
                points.extend([(x+offset, y), (u+offset, v)])
            previous = direction
        x, y = center(path[-1])
        draw.line([*points, (x, y)], fill=PATH_COLOR, width=PATH_WIDTH)
        radius = pitch * FACE_RADIUS
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=FACE_COLOR)
        for dx in EYE_OFFSETS:
            draw.ellipse((x+dx-EYE_HALF_WIDTH, y+EYE_TOP, x+dx+EYE_HALF_WIDTH, y+EYE_BOTTOM), fill="black")
    return image

