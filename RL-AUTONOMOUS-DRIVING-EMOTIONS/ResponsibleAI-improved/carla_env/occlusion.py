"""Visibility gating for the dashboard camera in the parked-van scenario."""
import numpy as np


def projected_box(vertices, camera_inverse, width, height):
    """Project CARLA bounding-box corners into the 90 degree dashboard image."""
    p = np.array([[v.x, v.y, v.z, 1] for v in vertices]) @ np.asarray(camera_inverse).T
    if np.max(p[:, 0]) <= 0:
        return None
    focal = width / 2
    depth = np.maximum(p[:, 0], 0.01)
    u = focal + focal * p[:, 1] / depth
    v = height / 2 - focal * p[:, 2] / depth
    x0, y0 = max(0, int(np.floor(min(u)))), max(0, int(np.floor(min(v))))
    x1, y1 = min(width, int(np.ceil(max(u))) + 1), min(height, int(np.ceil(max(v))) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    return (x0, y0, x1, y1)


def visibility(rgb, camera_inverse, actors):
    """Match rendered semantic pixels to projected actors, nearest first.

    The instance numbers in this CARLA build are separate from RPC actor IDs.
    Give each rendered instance to at most one actor in overlapping projections.
    """
    height, width = rgb.shape[:2]
    counts = {a.id: 0 for a in actors}
    boxes = []
    for actor in actors:
        vertices = actor.bounding_box.get_world_vertices(actor.get_transform())
        rect = projected_box(vertices, camera_inverse, width, height)
        if rect:
            x = actor.get_location()
            depth = np.dot(camera_inverse[0], [x.x, x.y, x.z, 1])
            boxes.append((depth, actor.id, 12 if actor.type_id.startswith("walker.") else 15, rect))
    claimed = set()
    for _, actor_id, tag, (x0, y0, x1, y1) in sorted(boxes):
        crop = rgb[y0:y1, x0:x1]
        pixels = crop[crop[:, :, 0] == tag]
        if len(pixels):
            keys, sizes = np.unique(pixels[:, 1:].astype(np.int32) @ [256, 1], return_counts=True)
            for n in np.argsort(-sizes):
                key = (tag, int(keys[n]))
                if key not in claimed:
                    counts[actor_id] = int(sizes[n])
                    claimed.add(key)
                    break
    return counts


def visible_actors(actors, pixels):
    return [actor for actor in actors if not actor.type_id.startswith("walker.")
            or pixels.get(actor.id, 0) > 0]
