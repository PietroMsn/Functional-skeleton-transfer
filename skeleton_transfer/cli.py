"""
A Functional Skeleton Transfer - command line entry point.

Transfers the SMPL skeleton onto a target shape and shows the result.

The SMPL model is not distributed with the code: download it from
https://smpl.is.tue.mpg.de ("SMPL for Python", v1.1.0) and copy
``basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl`` into ``data/`` (or pass its
path with ``--source``).

Examples
--------
Run on the example target of the paper (``data/`` folder)::

    skeleton-transfer

Run on another target, save the joints and skip the viewer::

    skeleton-transfer --target data/my_shape.mat --output joints.npz --no-plot

Any mesh format, with the 7 landmark indices in a text file::

    skeleton-transfer --target scan.obj --target-landmarks scan_landmarks.txt

Target point cloud (no faces)::

    skeleton-transfer --target data/my_scan.mat --target-point-cloud

MHR (Momentum Human Rig) as the source, from a folder with its ``rig.npz``
and ``lod1.npz`` (see :mod:`skeleton_transfer.mhr`)::

    skeleton-transfer --source path/to/mhr-assets

``python main.py`` from the repository root is equivalent.
"""

import argparse
import logging
import time

import numpy as np

from . import TransferConfig, load_smpl_source, load_target, transfer_skeleton
from .mhr import is_mhr_folder, load_mhr_source
from .shapes import EXAMPLE_TARGET


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source",
        help="SMPL model (official .pkl, or a .mat export), or a folder with the MHR rig assets "
        "(rig.npz, lod1.npz); default: the SMPL model found in data/",
    )
    parser.add_argument(
        "--target", default=EXAMPLE_TARGET, help="target shape: .mat file or mesh (.obj, .off, .ply, ...)"
    )
    parser.add_argument(
        "--target-landmarks",
        help="text file with the target landmark vertex indices, same order as the source ones "
        "(required for mesh files, overrides the ones stored in a .mat file)",
    )
    parser.add_argument("--one-based-landmarks", action="store_true", help="landmark indices start from 1")
    parser.add_argument(
        "--target-point-cloud", action="store_true", help="treat the target as a point cloud (ignore faces)"
    )
    parser.add_argument("--output", help="save joints, maps and regressor to this .npz file")
    parser.add_argument("--no-plot", action="store_true", help="do not open the 3D viewer")
    parser.add_argument("--screenshot", help="save the 3D view to this image instead of opening a window")
    parser.add_argument(
        "--plot-results",
        metavar="NPZ",
        help="skip the computation and only plot results previously saved with --output",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="only print warnings and errors")
    return parser.parse_args(argv)


def _load_source(path):
    """SMPL from a model file, MHR from a folder of rig assets."""
    return load_mhr_source(path) if is_mhr_folder(path) else load_smpl_source(path)


def _load_target(args):
    return load_target(
        args.target,
        landmarks=args.target_landmarks,
        one_based_landmarks=args.one_based_landmarks,
        point_cloud=args.target_point_cloud,
    )


def plot_saved_results(args):
    """Plot a ``.npz`` file written by ``--output`` (no computation)."""
    from .transfer import TransferResult
    from .visualization import plot_transfer

    source = _load_source(args.source)
    target = _load_target(args)
    saved = np.load(args.plot_results)
    result = TransferResult(
        joints_spectral=saved["joints_spectral"],
        joints_pointwise=saved["joints_pointwise"],
        regressor=saved["regressor"],
        mask=None,  # not saved, not needed for plotting
        C=saved["C"],
        p2p=saved["p2p"],
    )
    plot_transfer(source, target, result, screenshot=args.screenshot)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")

    try:
        if args.plot_results:
            plot_saved_results(args)
            return
        source = _load_source(args.source)
        target = _load_target(args)
    except (FileNotFoundError, ValueError) as err:  # missing model / data: a message, not a traceback
        raise SystemExit(f"Error: {err}")

    config = TransferConfig(target_is_point_cloud=args.target_point_cloud)
    # Every parameter can be changed here, e.g.:
    # config.functional_map.n_eigs_final = 80
    # config.regressor.skinning_weight_threshold = 0.2

    start = time.perf_counter()
    result = transfer_skeleton(source, target, config)
    logging.info("Skeleton transferred in %.0f s.", time.perf_counter() - start)

    if args.output:
        np.savez(
            args.output,
            joints_spectral=result.joints_spectral,
            joints_pointwise=result.joints_pointwise,
            parents=source.parents,
            C=result.C,
            p2p=result.p2p,
            regressor=result.regressor,
        )
        logging.info("Results saved to %s", args.output)

    if not args.no_plot or args.screenshot:
        try:
            import pyvista  # noqa: F401
        except ImportError:
            logging.warning('The viewer needs PyVista: pip install -e ".[viz]" (or run with --no-plot).')
            return
        from .visualization import plot_transfer

        plot_transfer(source, target, result, screenshot=args.screenshot)


if __name__ == "__main__":
    main()
