"""Draw Baker stimuli and development contact sheets in memory."""
from functools import lru_cache
from vlmbtom.config import BAKER_CAMPUS_SOURCE, require_source

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vlmbtom.representation.baker_geometry import occluded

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
SHEET_COLUMNS = 3
CAMPUS_TILE_WIDTH = 384
CAMPUS_TILE_HEIGHT = 168
CAMPUS_ROW_HEIGHT = 188
HALL_TILE_SIZE = (240, 203)
HALL_ROW_HEIGHT = 230
HALL_COLUMN_WIDTH = 260
HALL_SHEET_ROWS = 4
TILE_LABEL_HEIGHT = 20
PARKING_COLOR = (242, 242, 0)
PLAY_LABEL_COLOR = (0, 204, 0)
EYE_OFFSETS = (-12, 12)
EYE_HALF_WIDTH = 4
EYE_TOP, EYE_BOTTOM = -10, -2
ENTRANCE_DASH_SPACING = 6
ENTRANCE_DASH_LENGTH = 12


@lru_cache
def _sprite(name):
    """Read a source PNG by name and return the display-sized RGBA sprite."""
    return Image.open(require_source(SPRITES / name, "Baker campus sprite")).convert("RGBA").resize(
        (round(SPRITE_WIDTH*SCALE), round(SPRITE_HEIGHT*SCALE)), Image.Resampling.LANCZOS)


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


def _truck_picture(scene, frame, question, eating=None):
    """Draw scene at zero-based frame, using question styling when requested.

    eating overrides the displayed face when supplied. Return the RGB picture.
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
        if loc and question and role == 1:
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
    mask = shadow_mask(size, buildings, tuple(pos))
    pixels = np.array(im)
    pixels[mask] = shadow_rgb(pixels[mask])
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


def truck_sheet(pictures):
    """Return an RGB check sheet for ordered step pictures followed by the question image."""
    sheet = Image.new("RGB", (CAMPUS_TILE_WIDTH*SHEET_COLUMNS, CAMPUS_ROW_HEIGHT*((len(pictures)+SHEET_COLUMNS-1)//SHEET_COLUMNS)), "white")
    for j, picture in enumerate(pictures):
        x, y = j%SHEET_COLUMNS*CAMPUS_TILE_WIDTH, j//SHEET_COLUMNS*CAMPUS_ROW_HEIGHT
        tile = picture.resize((CAMPUS_TILE_WIDTH, CAMPUS_TILE_HEIGHT), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y+TILE_LABEL_HEIGHT))
        label = "Question" if j == len(pictures)-1 else f"Step {j+1}"
        ImageDraw.Draw(sheet).text((x+4, y+2), label, fill="black")
    return sheet


def hall_sheet(tiles):
    """Return an RGB check sheet for tiles supplied as ordered (label, picture) pairs."""
    sheet = Image.new("RGB", (SHEET_COLUMNS*HALL_COLUMN_WIDTH, HALL_SHEET_ROWS*HALL_ROW_HEIGHT), "white")
    for i, (label, picture) in enumerate(tiles):
        x, y = (i % SHEET_COLUMNS)*HALL_COLUMN_WIDTH, (i // SHEET_COLUMNS)*HALL_ROW_HEIGHT
        sheet.paste(picture.resize(HALL_TILE_SIZE, Image.Resampling.LANCZOS), (x, y+TILE_LABEL_HEIGHT))
        ImageDraw.Draw(sheet).text((x+8, y+4), label, fill="black")
    return sheet
