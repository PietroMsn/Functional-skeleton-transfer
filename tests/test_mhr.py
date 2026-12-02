import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from skeleton_transfer.mhr import (
    MHR_BODY_JOINTS,
    is_mhr_folder,
    load_mhr_source,
    reduce_skeleton,
    rest_joint_positions,
)

from .conftest import DATA_DIR

#: Folder with the MHR rig assets (rig.npz, lod1.npz); the tests on the real
#: model are skipped without it.
MHR_ASSETS = os.environ.get("MHR_ASSETS", os.path.join(DATA_DIR, "mhr"))


def test_rest_joint_positions_invert_the_bind_pose(rng):
    joints = rng.normal(size=(5, 3))
    rotations = Rotation.random(5, random_state=1)
    scale = rng.uniform(0.5, 2.0, size=(5, 1))
    # world -> joint frame: p_joint = s R (p - joint) = t + s R p
    t = -scale * rotations.apply(joints)
    inverse_bind_pose = np.hstack((t, rotations.as_quat(), scale))
    assert np.allclose(rest_joint_positions(inverse_bind_pose), joints)


def test_reduce_skeleton_merges_helpers_into_their_kept_ancestor():
    #        world(0) -> root(1) -> arm(2) -> twist(3)
    #                                     -> hand(4) -> finger(5)
    names = ["world", "root", "arm", "twist", "hand", "finger"]
    parents = np.array([-1, 0, 1, 2, 2, 4])
    weights = np.eye(6)
    kept, new_parents, reduced = reduce_skeleton(names, parents, weights, ["root", "arm", "hand"])
    assert list(kept) == [1, 2, 4]
    assert list(new_parents) == [0, 0, 1]
    # world -> root, twist -> arm, finger -> hand
    assert np.array_equal(reduced.argmax(axis=1), [0, 0, 1, 1, 2, 2])
    with pytest.raises(ValueError):
        reduce_skeleton(names, parents, weights, ["root", "elbow"])


@pytest.mark.skipif(not is_mhr_folder(MHR_ASSETS), reason="MHR assets not available (set MHR_ASSETS)")
def test_mhr_source():
    source = load_mhr_source(MHR_ASSETS)
    assert source.joints.shape == (len(MHR_BODY_JOINTS), 3)
    assert np.allclose(source.skinning_weights.sum(axis=1), 1, atol=1e-5)
    assert (source.skinning_weights > 0.1).any(axis=0).all()  # every joint has its vertices
    assert 1.5 < np.ptp(source.vertices[:, 1]) < 2.0  # metres
    v = source.vertices[source.landmarks]
    assert v[2, 1] == source.vertices[:, 1].max()  # top of the head
    assert v[1, 2] > 0 > v[0, 2]  # chest in front, back behind
    assert v[3, 0] < 0 < v[6, 0] and v[4, 0] < 0 < v[5, 0]  # right on -X, left on +X


needs_mhr = pytest.mark.skipif(not is_mhr_folder(MHR_ASSETS), reason="MHR assets not available (set MHR_ASSETS)")


@needs_mhr
def test_mhr_identity_and_finger_joints():
    mean = load_mhr_source(MHR_ASSETS)
    other = load_mhr_source(MHR_ASSETS, identity=np.eye(45)[0] * 2)
    assert not np.allclose(other.vertices, mean.vertices)
    assert np.allclose(other.joints, mean.joints)  # the skeleton does not depend on the identity
    fingers = [f"{s}_{f}{i}" for s in "lr" for f in ("index", "middle", "ring") for i in (1, 2, 3)]
    hands = load_mhr_source(MHR_ASSETS, joints=list(MHR_BODY_JOINTS) + fingers)
    assert hands.n_joints == len(MHR_BODY_JOINTS) + len(fingers)
    assert np.allclose(hands.skinning_weights.sum(axis=1), 1, atol=1e-5)
    with pytest.raises(ValueError):
        load_mhr_source(MHR_ASSETS, joints=list(MHR_BODY_JOINTS) + ["l_eye_null"])  # not skinned
    with pytest.raises(FileNotFoundError):
        load_mhr_source(MHR_ASSETS, lod=9)


@needs_mhr
def test_mhr_transfer_onto_itself():
    """The MHR skeleton transferred onto the (subsampled) MHR mesh as a point cloud."""
    from skeleton_transfer import TransferConfig, transfer_skeleton
    from skeleton_transfer.shapes import TargetShape

    source = load_mhr_source(MHR_ASSETS)
    rng = np.random.default_rng(0)
    keep = np.union1d(rng.choice(len(source.vertices), 8000, replace=False), source.landmarks)
    target = TargetShape(vertices=source.vertices[keep], faces=None, landmarks=np.searchsorted(keep, source.landmarks))
    result = transfer_skeleton(source, target, TransferConfig(target_is_point_cloud=True))
    error = np.linalg.norm(result.joints_spectral - source.joints, axis=1)
    assert error.mean() < 0.02 and error.max() < 0.06
