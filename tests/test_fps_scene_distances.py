"""A plan read back from the scene keeps each distance's document fields.

``fps_load`` draws one measurement per distance; ``model_from_scene`` (what
``fps_save`` writes and the labelling network edits) used to rebuild each
distance as a bare pair of names, so saving a loaded plan dropped its Förster
radius, declared distance, errors and type.
"""

from __future__ import annotations

from types import SimpleNamespace

from chimol.plugins.labelling.fps import model_from_scene


def _av(name: str) -> SimpleNamespace:
    av = SimpleNamespace(position_name=name, params={"chain": "A", "residue_seq_number": 1})
    return SimpleNamespace(name=name, state=SimpleNamespace(av=av))


def test_a_loaded_distance_keeps_its_fields_and_a_hand_drawn_one_its_pair():
    fields = {
        "position1_name": "D36",
        "position2_name": "A132",
        "Forster_radius": 52,
        "distance": 37.6,
        "distance_type": "RDAMean",
        "error_neg": 5.8,
        "error_pos": 5.8,
    }
    viewer = SimpleNamespace(
        objects={"D36": _av("D36"), "A132": _av("A132")},
        measurements={
            "36_132": {"kind": "distance", "positions_named": ("D36", "A132"), "fps_fields": fields},
            "D36_A132": {"kind": "distance"},
        },
    )
    model = model_from_scene(viewer)
    assert model.distances["36_132"] == fields
    assert model.distances["D36_A132"] == {"position1_name": "D36", "position2_name": "A132"}
