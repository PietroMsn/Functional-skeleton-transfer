"""
MHR (Momentum Human Rig) as the source.

MHR is by Meta Platforms, Inc.: original code and assets at
https://github.com/facebookresearch/MHR, under the Apache License 2.0
(https://github.com/facebookresearch/MHR/blob/main/LICENSE); cite
"MHR: Momentum Human Rig", arXiv:2511.15586 (2025). This module is
independent code that reads the published asset format (rig.npz,
lod<N>.npz); it contains no MHR code or data.

MHR is not distributed with this code. Download the converted rig assets of a
release (pure NumPy, no PyTorch or PyMomentum needed), e.g. for v1.2.2::

    mhr-assets-v1-common.zip  ->  rig.npz      (skeleton, bind pose)
    mhr-assets-v1-lod1.zip    ->  lod1.npz     (mesh and skinning of LOD 1)

from https://github.com/facebookresearch/MHR/releases and unzip both into
the same folder (``pip install mhr`` and ``mhr-download-assets --lod 1`` do
the same).

The source of the transfer is the MHR template in its rest (T) pose:

- **mesh**: ``base_shape`` of the chosen LOD, optionally with identity
  blend shapes, converted from centimetres to metres;
- **joints**: the rest-pose joint positions, from the inverse bind pose;
- **skeleton**: MHR has 127 joints, many of them helpers (twist joints of
  the limbs, finger and face joints, end points) that carry the skinning
  instead of the anatomical joint (the upper arm is skinned to its five
  twist joints, not to ``l_uparm``). The transfer needs every joint to
  have skinned vertices (its regressor is localized on them, see
  :func:`.regressor.locality_mask`), so we keep a subset of joints
  (:data:`MHR_BODY_JOINTS` by default, an SMPL-like body skeleton of 23
  joints) and give the skinning weights of every other joint to its
  nearest kept ancestor (the twist joints to their bone, the fingers to
  the wrist, jaw, tongue and eyes to the head);
- **landmarks**: the 7 landmarks of the paper, in the same order as
  :data:`.shapes.SMPL_LANDMARKS` (back, chest, top of the head, right hand,
  right foot, left foot, left hand), found on the mesh by simple geometric
  rules (:func:`mhr_landmarks`), so the targets annotated for SMPL work
  unchanged.

MHR uses the axes of SMPL (+X the character's left, +Y up, +Z front).
"""

import os
from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .shapes import SourceShape

#: Body skeleton kept by default (MHR joint names), in an order where every
#: parent comes before its children.
MHR_BODY_JOINTS = (
    "root",
    "l_upleg", "l_lowleg", "l_foot", "l_ball",
    "r_upleg", "r_lowleg", "r_foot", "r_ball",
    "c_spine0", "c_spine1", "c_spine2", "c_spine3",
    "c_neck", "c_head",
    "l_clavicle", "l_uparm", "l_lowarm", "l_wrist",
    "r_clavicle", "r_uparm", "r_lowarm", "r_wrist",
)  # fmt: skip

#: Number of identity blend shapes of MHR (the first of ``shape_vectors``;
#: the 72 facial expressions follow).
N_IDENTITY = 45

CENTIMETRES = 0.01


def find_mhr_assets(folder: str, lod: int = 1):
    """Paths of ``rig.npz`` and ``lod<lod>.npz`` in ``folder`` (or its ``assets`` subfolder)."""
    for base in (folder, os.path.join(folder, "assets")):
        rig, mesh = os.path.join(base, "rig.npz"), os.path.join(base, f"lod{lod}.npz")
        if os.path.isfile(rig) and os.path.isfile(mesh):
            return rig, mesh
    raise FileNotFoundError(
        f"MHR assets not found in {folder!r}: it must contain rig.npz and lod{lod}.npz, from "
        "mhr-assets-v1-common.zip and mhr-assets-v1-lod{lod}.zip of a release of "
        "https://github.com/facebookresearch/MHR (or `mhr-download-assets --lod 1`)."
    )


def is_mhr_folder(path: Optional[str]) -> bool:
    """True if ``path`` is a folder with the converted MHR rig assets."""
    if not path or not os.path.isdir(path):
        return False
    return any(os.path.isfile(os.path.join(base, "rig.npz")) for base in (path, os.path.join(path, "assets")))


def rest_joint_positions(inverse_bind_pose: np.ndarray) -> np.ndarray:
    """Joint positions of the rest pose from the inverse bind pose.

    Each row ``(t, q, s)`` (translation, quaternion ``x, y, z, w``, scale)
    maps a point of the world to the frame of the joint,
    ``p_joint = t + s R(q) p``; the joint is where ``p_joint = 0``.
    """
    t, q, s = inverse_bind_pose[:, :3], inverse_bind_pose[:, 3:7], inverse_bind_pose[:, 7:]
    return -Rotation.from_quat(q).inv().apply(t / s)


def reduce_skeleton(names: Sequence[str], parents: np.ndarray, weights: np.ndarray, keep: Sequence[str]):
    """Keep only the joints ``keep`` of a skeleton.

    The skinning weights of every other joint go to its nearest ancestor in
    ``keep`` (joints with no kept ancestor, such as MHR's ``body_world``, go
    to the first kept joint, the new root).

    Returns the indices of the kept joints in the full skeleton, their
    parents in the reduced skeleton (the root points to itself) and the
    reduced ``(n_vertices, len(keep))`` weights.
    """
    index = {name: i for i, name in enumerate(names)}
    missing = [name for name in keep if name not in index]
    if missing:
        raise ValueError(f"unknown MHR joints: {', '.join(missing)}")
    kept = np.array([index[name] for name in keep])
    position = {j: k for k, j in enumerate(kept)}

    def nearest_kept(j):
        while j >= 0 and j not in position:
            j = int(parents[j])
        return position.get(j, 0)

    owner = np.array([nearest_kept(j) for j in range(len(names))])
    reduced = np.zeros((weights.shape[0], len(kept)))
    np.add.at(reduced.T, owner, weights.T)
    new_parents = np.array([nearest_kept(int(parents[j])) if parents[j] >= 0 else 0 for j in kept])
    new_parents[0] = 0
    if np.any(new_parents[1:] == np.arange(1, len(kept))):
        raise ValueError("the kept joints do not form a tree rooted at the first one")
    return kept, new_parents, reduced


def mhr_landmarks(vertices: np.ndarray) -> np.ndarray:
    """The 7 landmarks of the paper on a human in T pose with SMPL's axes.

    Order of :data:`.shapes.SMPL_LANDMARKS`: back, chest, top of the head,
    right hand, right foot, left foot, left hand.

    - top of the head: the highest vertex;
    - hands: the vertices farthest to each side (fingertips);
    - feet: the most forward vertex among those in the lowest 8% of the
      height, on each side (toe tips);
    - chest and back: the most forward / backward vertex within 2% of the
      height from the midline, at 76% of the height from the floor (the
      height of the SMPL landmarks).
    """
    v = np.asarray(vertices, dtype=float)
    floor, height = v[:, 1].min(), np.ptp(v[:, 1])
    y = (v[:, 1] - floor) / height
    head = np.argmax(v[:, 1])
    right_hand, left_hand = np.argmin(v[:, 0]), np.argmax(v[:, 0])

    def extreme(selection, values):
        candidates = np.flatnonzero(selection)
        return candidates[np.argmax(values[candidates])]

    low = y < 0.08
    right_foot = extreme(low & (v[:, 0] < 0), v[:, 2])
    left_foot = extreme(low & (v[:, 0] > 0), v[:, 2])
    torso = (np.abs(v[:, 0]) < 0.02 * height) & (np.abs(y - 0.76) < 0.01)
    chest, back = extreme(torso, v[:, 2]), extreme(torso, -v[:, 2])
    return np.array([back, chest, head, right_hand, right_foot, left_foot, left_hand])


def load_mhr_source(
    folder: str,
    lod: int = 1,
    joints: Sequence[str] = MHR_BODY_JOINTS,
    identity: Optional[np.ndarray] = None,
    landmarks: Optional[np.ndarray] = None,
) -> SourceShape:
    """Load the MHR template as the source of the transfer.

    Parameters
    ----------
    folder : folder with ``rig.npz`` and ``lod<lod>.npz`` (see the module docstring)
    lod : level of detail of the mesh (1 has 18439 vertices, like a dense SMPL)
    joints : MHR joint names to keep, parents before children (default:
        :data:`MHR_BODY_JOINTS`); the others are merged into their nearest
        kept ancestor
    identity : optional ``(45,)`` identity coefficients. They change the
        mesh only: the MHR skeleton does not depend on them, so keep them
        small or leave them out (the default, the mean MHR body)
    landmarks : landmark vertices; default :func:`mhr_landmarks`
    """
    rig_path, lod_path = find_mhr_assets(folder, lod)
    rig, mesh = np.load(rig_path), np.load(lod_path)

    vertices = mesh["base_shape"].astype(float)
    if identity is not None:
        identity = np.asarray(identity, dtype=float).ravel()
        if identity.size > N_IDENTITY:
            raise ValueError(f"MHR has {N_IDENTITY} identity coefficients, got {identity.size}")
        vertices = vertices + np.tensordot(identity, mesh["shape_vectors"][: identity.size], axes=1)

    names = [str(n) for n in rig["joint_names"]]
    full_weights = np.zeros((len(vertices), len(names)))
    rows = np.repeat(np.arange(len(vertices)), mesh["skin_indices"].shape[1])
    np.add.at(full_weights, (rows, mesh["skin_indices"].ravel()), mesh["skin_weights"].ravel())

    kept, parents, weights = reduce_skeleton(names, rig["joint_parents"], full_weights, joints)
    empty = [joints[k] for k in np.flatnonzero(weights.max(axis=0) < 1e-3)]
    if empty:
        raise ValueError(f"MHR joints without skinned vertices (merge them into another one): {', '.join(empty)}")

    vertices = vertices * CENTIMETRES
    joint_positions = rest_joint_positions(rig["inverse_bind_pose"].astype(float))[kept] * CENTIMETRES
    return SourceShape(
        vertices=vertices,
        faces=np.asarray(mesh["faces"], dtype=int),
        joints=joint_positions,
        parents=parents,
        skinning_weights=weights,
        landmarks=mhr_landmarks(vertices) if landmarks is None else np.asarray(landmarks, dtype=int),
    )
