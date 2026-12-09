#!/usr/bin/env python
"""
Step 1: segment the anatomy of every BL and FU scan with TotalSegmentator ("total" task, pretrained,
nothing is trained) and save the centre of every structure.

For every scan we write two files into <out>/<patient>/:
  <scan>_seg.nii.gz   the TotalSegmentator label map (one value per structure, 117 structures)
  <scan>.json         one entry per structure that is present:
                        name, voxels, volume_ml, centre_mm (world coordinates, x y z),
                        touches_edge (structure reaches the first or last z slice of the scan),
                        usable = voxels > MIN_VOXELS and not touches_edge
                      plus the scan geometry (size, spacing, z range in mm).
The .json is written LAST, so its existence means "this scan is done". A restarted job skips
every scan that already has its .json.

Why drop structures at the top/bottom edge: if the scan cuts a structure off, its centre is the
centre of the part we can see, not of the whole structure, so it would give a wrong shift.

By default only train + val patients are processed. Test patients only with --splits test
(the final test run, asked for on 2026-12-09); the settings are never tuned on them.

Usage:
  python segment_anatomy.py --task-index 3          # patient number 3 of the train+val list (Slurm array)
  python segment_anatomy.py --splits test --task-index 3   # patient number 3 of the test list
  python segment_anatomy.py --pids 006f52e910       # specific patients
  python segment_anatomy.py --list                  # print the patient list with its index
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

MIN_VOXELS = 500          # smaller structures are kept in the json but marked not usable


def patient_list(data, splits):
    """Patients of the given splits, in this order and in the order of data_split.json."""
    split = json.load(open(os.path.join(data, "data_split.json")))
    return [(pid, s) for s in splits for pid in split[s]], set(split["test"])


def scans_of(data, pid):
    """All BL and FU image files of one patient, e.g. ['BL_img_00', 'FU_img_00', 'FU_img_01']."""
    names = sorted(os.listdir(os.path.join(data, "inputsTr")))
    pattern = re.compile(rf"^{pid}_((BL|FU)_img_\d\d)\.nii\.gz$")
    return [m.group(1) for m in map(pattern.match, names) if m]


def structure_table(seg, label_names):
    """Centre (mm), voxel count and edge flag of every label present in the label map 'seg'."""
    arr = sitk.GetArrayFromImage(seg)                       # z, y, x
    n_labels = max(label_names) + 1
    flat = arr.ravel().astype(np.int64)
    counts = np.bincount(flat, minlength=n_labels)

    # mean voxel index per label, computed for all labels at once with bincount
    z, y, x = np.indices(arr.shape, sparse=True)
    sums = [np.bincount(flat, weights=np.broadcast_to(c, arr.shape).ravel(), minlength=n_labels)
            for c in (x, y, z)]                             # x, y, z order, like SimpleITK
    on_edge = set(np.unique(arr[0])) | set(np.unique(arr[-1]))   # labels in the first / last z slice

    voxel_ml = float(np.prod(seg.GetSpacing())) / 1000.0
    table = {}
    for label, name in label_names.items():
        n = int(counts[label])
        if n == 0:
            continue                                         # structure not found in this scan
        centre_vox = [float(s[label] / n) for s in sums]
        centre_mm = seg.TransformContinuousIndexToPhysicalPoint(centre_vox)
        touches = bool(label in on_edge)
        table[name] = dict(label=int(label), voxels=n, volume_ml=round(n * voxel_ml, 2),
                           centre_mm=[round(c, 2) for c in centre_mm], touches_edge=touches,
                           usable=bool(n > MIN_VOXELS and not touches))
    return table


def scan_geometry(img):
    size, spacing = np.array(img.GetSize()), np.array(img.GetSpacing())
    z_first = img.TransformIndexToPhysicalPoint([0, 0, 0])[2]
    z_last = img.TransformIndexToPhysicalPoint([0, 0, int(size[2]) - 1])[2]
    return dict(size=size.tolist(), spacing=spacing.round(4).tolist(),
                z_range_mm=sorted([round(z_first, 1), round(z_last, 1)]),
                length_z_mm=round(float(size[2] * spacing[2]), 1))


def process_patient(data, out, pid, label_names, device):
    from totalsegmentator.python_api import totalsegmentator   # imported here: slow to import
    pdir = Path(out) / pid
    pdir.mkdir(parents=True, exist_ok=True)
    for scan in scans_of(data, pid):
        done = pdir / f"{scan}.json"
        if done.exists():
            print(f"{pid} {scan}: already done, skipped", flush=True)
            continue
        img_path = os.path.join(data, "inputsTr", f"{pid}_{scan}.nii.gz")
        seg_path = pdir / f"{scan}_seg.nii.gz"
        t0 = time.time()
        if not seg_path.exists():
            # ml=True: one multi-label file instead of 117 binary files
            totalsegmentator(img_path, str(seg_path), ml=True, task="total", device=device, quiet=True)
        t_seg = time.time() - t0

        img = sitk.ReadImage(img_path)
        seg = sitk.ReadImage(str(seg_path))
        # the label map must sit on the same voxel grid as the CT, otherwise the centres are wrong
        assert seg.GetSize() == img.GetSize(), f"{scan}: label map size differs from the CT"
        assert np.allclose(seg.GetOrigin(), img.GetOrigin(), atol=1e-2), f"{scan}: origin differs"
        table = structure_table(seg, label_names)

        info = dict(patient=pid, scan=scan, geometry=scan_geometry(img), seconds=round(t_seg, 1),
                    n_present=len(table), n_usable=sum(s["usable"] for s in table.values()),
                    structures=table)
        tmp = done.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(done)                                    # atomic: a half-written json never counts
        print(f"{pid} {scan}: {info['n_present']} structures, {info['n_usable']} usable, "
              f"segmentation {t_seg:.0f} s, total {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.expanduser("~/ML_project/work_v02/data/Longitudinal_CT"))
    ap.add_argument("--out", default=os.path.expanduser("~/ML_project/work_v02/results/landmark_box/anatomy"))
    ap.add_argument("--task-index", type=int, help="index into the train+val patient list (Slurm array id)")
    ap.add_argument("--pids", nargs="*", help="patient ids to process")
    ap.add_argument("--list", action="store_true", help="print the patient list and stop")
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"],
                    help="which patients (default train val; test only when asked for explicitly)")
    args = ap.parse_args()

    patients, test_ids = patient_list(args.data, args.splits)
    if args.list:
        for i, (pid, s) in enumerate(patients):
            print(i, pid, s)
        return
    if args.task_index is not None:
        if args.task_index >= len(patients):
            sys.exit(f"task index {args.task_index} >= {len(patients)} patients")
        pids = [patients[args.task_index][0]]
    else:
        pids = args.pids or []
    for pid in pids:
        if pid in test_ids and "test" not in args.splits:
            sys.exit(f"{pid} is a TEST patient: refused (add --splits test).")

    from totalsegmentator.map_to_binary import class_map
    label_names = class_map["total"]                         # {label value: structure name}
    for pid in pids:
        process_patient(args.data, args.out, pid, label_names, args.device)


if __name__ == "__main__":
    main()
