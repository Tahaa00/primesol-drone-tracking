from types import SimpleNamespace

import numpy as np
import pytest

from synth3d.masks import (
    _MAX_ID,
    MaskRenderer,
    _assign_ids,
    _decode_ids,
    _id_color,
    _mask_visible,
    _visible_collections,
)


def test_mask_ids_survive_half_float_with_thousands_of_named_occluders():
    occluders = [f"occluder_{index}" for index in range(3000)]
    static_ids = _assign_ids([*occluders, occluders[0]])
    drone_ids = _assign_ids(["drone_1", "drone_2"], start=len(static_ids) + 1)
    ids = {**static_ids, **drone_ids}
    colors = np.array([_id_color(code) for code in ids.values()], dtype=np.float32)

    for coverage in (1.0, 0.6):
        pixels = (colors * coverage).astype(np.float16).astype(np.float32)
        decoded = _decode_ids(pixels)
        np.testing.assert_array_equal(decoded, list(ids.values()))
        assert len(set(decoded)) == 3002
        names = dict(zip(decoded, ids))
        assert names[drone_ids["drone_1"]] == "drone_1"
        assert names[drone_ids["drone_2"]] == "drone_2"
        assert names[static_ids[occluders[-1]]] == occluders[-1]


def test_mask_id_limit_and_background():
    last = _assign_ids(["last"], start=_MAX_ID)["last"]
    pixels = np.array([_id_color(last), (0, 0, 0, 0)], dtype=np.float16).astype(np.float32)
    np.testing.assert_array_equal(_decode_ids(pixels), [_MAX_ID, 0])
    with pytest.raises(ValueError, match=f"at most {_MAX_ID} distinct IDs"):
        _assign_ids(["last", "overflow"], start=_MAX_ID)


class Collection:
    def __init__(self, *, hide_render=False, hide_viewport=False):
        self.hide_render = hide_render
        self.hide_viewport = hide_viewport


def layer(collection, *children, exclude=False, hide_viewport=False):
    return SimpleNamespace(collection=collection, children=children,
                           exclude=exclude, hide_viewport=hide_viewport)


def test_mask_visibility_respects_hidden_and_excluded_collection_paths():
    root, visible, nested, shared = (Collection() for _ in range(4))
    render_hidden = Collection(hide_render=True)
    viewport_hidden = Collection(hide_viewport=True)
    layer_hidden, excluded = Collection(), Collection()
    collection_tree = layer(
        root,
        layer(render_hidden, layer(nested)),
        layer(viewport_hidden),
        layer(layer_hidden, hide_viewport=True),
        layer(excluded, layer(shared), exclude=True),
        layer(visible, layer(shared)),
    )
    disabled = Collection()
    scene = SimpleNamespace(view_layers=[
        SimpleNamespace(use=True, layer_collection=collection_tree),
        SimpleNamespace(use=False, layer_collection=layer(disabled)),
    ])
    collections = _visible_collections(scene)
    assert collections == {root, visible, shared}

    obj = SimpleNamespace(hide_render=False, hide_viewport=False, users_collection=[excluded, shared])
    assert _mask_visible(obj, collections)
    obj.hide_render = True
    assert not _mask_visible(obj, collections)
    obj.hide_render, obj.hide_viewport = False, True
    assert not _mask_visible(obj, collections)
    obj.hide_viewport, obj.users_collection = False, [nested]
    assert not _mask_visible(obj, collections)


def test_fully_hidden_drone_has_no_silhouette_window():
    renderer = MaskRenderer.__new__(MaskRenderer)
    renderer.corners = {1: []}
    assert renderer._window(1, None, 1280, 720) is None
