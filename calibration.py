"""Portable fitted parameters. Only numeric arrays and a JSON description go to disk."""
from dataclasses import asdict
import json

import numpy as np

from pressing_core.space import pair_models, press_kit as pk

VERSION = 1


def save_fit(path, fit, edition):
    surface, shape, phys, motion, choice = fit
    ids = sorted(motion)
    if not ids or shape is None or choice is None or set(ids) != set(motion.context):
        raise ValueError("Incomplete fit: expected structure, receiver choice and reference runs")
    meta = dict(schema=VERSION, edition=edition, training_ids=list(map(int, ids)),
                tracking_version="4.0", tracking_hz=pk.FPS, events_version=3,
                physics=asdict(phys), sigma=surface.sigma, base_rate=surface.base_rate,
                possessions=surface.n, hinge=shape.hinge, structure_n=shape.n)
    arrays = dict(surface=surface.p, structure=np.asarray(shape.coef), choice=choice,
                  velocity=np.stack([motion[k] for k in ids]),
                  context=np.stack([motion.context[k] for k in ids]))
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite parameters")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=json.dumps(meta, allow_nan=False), **arrays)
    tmp.replace(path)
    return meta


def load_fit(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        if (meta["schema"], meta["tracking_version"], meta["tracking_hz"], meta["events_version"]) != (
                VERSION, "4.0", pk.FPS, 3):
            raise ValueError("Incompatible calibration file")
        ids = meta["training_ids"]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Invalid calibration match IDs")
        p, coef, choice = data["surface"], data["structure"], data["choice"]
        velocity, context = data["velocity"], data["context"]
    if (p.shape != (68, 105) or coef.shape != (6,) or choice.shape != (9,)
            or velocity.shape != (len(ids), 11, 4) or context.shape != (len(ids), 11, 15, 19)
            or not all(np.isfinite(x).all() for x in (p, coef, choice, velocity, context))):
        raise ValueError("Corrupt calibration parameters")
    surface = pk.ValueSurface(meta["sigma"], p, meta["base_rate"], meta["possessions"])
    shape = pk.StructureValue(surface, tuple(coef), meta["hinge"], meta["structure_n"])
    motion = pair_models.MotionBank()
    motion.update(zip(ids, velocity))
    motion.context.update(zip(ids, context))
    return meta, (surface, shape, pk.Physics(**meta["physics"]), motion, choice)


def check_target(meta, row):
    if row["edition"] != meta["edition"]:
        raise ValueError("Calibration and target must belong to the same league and season")
    if int(row["match_id"]) in meta["training_ids"]:
        raise ValueError(f"Match {row['match_id']} contributed to this calibration. Use its held-out fold.")
