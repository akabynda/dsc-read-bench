"""Item 3, event-shift: no margin at the window edges. Where the core places events (several events or curves, or a lone
event when a mutator asks for it), an event may end at the very edge of the window instead of 5 K before it; it still
lies whole inside the window."""
from ..mutator import Mutator


def apply(scene, m):
    scene.rules.set("event-shift", "margin_K", 0.0)


MUTATOR = Mutator(
    number=3, _stream_id=6, key="event-shift", stage="events", title="Margin of events from the edge",
    apply=apply, params={},
)
