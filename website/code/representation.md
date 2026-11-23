# Representation

| Design | When the VLM proposes | Who fills the entries |
| --- | --- | --- |
| `format_choice` | Before reading each trial, from its pictures, instructions and question | The VLM reads the same pictures in five formats (`positions`, `grid`, `scene_graph`, `predicates`, `everything`). |
| `quantity_code` | After the fixed task reader produces development scenes | VLM-written functions execute on the task scene |

## Fixed scene records

The shared world validates fixed scenes and supplies scene-text controls. Its top-left coordinates increase to the right and down. Quantity programs receive their task-specific Python interface. [Quantity code](quantity-code.md)

| Method | Observation |
| --- | --- |
| `names(kind=None)` | Object names in record order, optionally filtered by kind. |
| `cell(name, step=0)`, `cells(name, step=0)` | One occupied cell or the ordered footprint at the specified step. |
| `fact(key, step=None)` | Trial-level or step-specific observations such as field choice, held box or eating. |

## Scene inventory

| Task | Objects | Recorded facts |
| --- | --- | --- |
| Wu | Players, boxes and star on the animation grid | Held box and countdown per step, terminal result per trial |
| Egg hunt | Entrances and eggs on two 25 × 19 fields | Selected field |
| Pirate | Land footprint, beach, ship and map | Whether the route visits the map |
| Campus | Student path, buildings, spots and truck occupancy | Eating in the final frame |
| Food hall | Entrance, corridor, hallways, cart spots and student path | Whether all carts are open |

For campus, the fixed scene control honors an explicit eating verdict when present. The quantity interface computes eating from the last path cell and truck locations.
