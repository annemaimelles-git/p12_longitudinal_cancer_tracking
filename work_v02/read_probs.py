"""For each tracked lesion: how much lesion probability did LL put at the true follow-up position?"""
import csv, glob, os
import numpy as np
import SimpleITK as sitk

ROOT = "/gpfs/helios/home/melles/ML_project/work/data/Longitudinal_CT"
DATA, TGT, RES = f"{ROOT}/inputsTr", f"{ROOT}/targetsTr", "results/ll_probs"
R_MM = 10.0                     # search radius around the true FU centre

out, shown = [], False
for pid in sorted(os.listdir(RES)):
    meta = {m["lesion_id"].strip(): m for m in csv.DictReader(open(f"{DATA}/{pid}.csv"))}
    cache = {}
    for npz in sorted(glob.glob(f"{RES}/{pid}/*_lesion_*.npz")):
        name = os.path.basename(npz)[:-4]
        fu_id = int(name.split("_FU_img_")[1].split("_")[0])
        lid = name.rsplit("_lesion_", 1)[1]
        m = meta.get(lid)
        if m is None:
            continue
        prob = np.load(npz)["probabilities"][1].astype(np.float32)   # lesion class, (z, y, x)
        if fu_id not in cache:
            r = sitk.ImageFileReader(); r.SetFileName(f"{DATA}/{pid}_FU_img_{fu_id:02d}.nii.gz"); r.ReadImageInformation()
            gtp = f"{TGT}/{pid}_FU_mask_{fu_id:02d}.nii.gz"
            gt = sitk.GetArrayFromImage(sitk.ReadImage(gtp)) if os.path.exists(gtp) else None
            cache[fu_id] = (np.array(r.GetSpacing()), gt)
        sp, gt = cache[fu_id]
        if not shown:
            print("prob shape (z,y,x):", prob.shape, "| GT mask shape:", None if gt is None else gt.shape)
            if gt is None:
                print("!! no GT mask found at", gtp, "-> 'max in GT' will be nan; check targetsTr file names")
            shown = True
        gidx = np.unravel_index(prob.argmax(), prob.shape)
        rec = dict(pid=pid, lid=lid, type=m["lesion_type"].strip(), topo=m["topology_class"].strip(),
                   vol=float(m["volume_bl"] or "nan"), gmax=float(prob.max()),
                   found=bool((prob >= 0.5).any()), near=np.nan, in_gt=np.nan, dist=np.nan)
        if m["cog_fu"].strip() and int(float(m["img_id_fu"])) == fu_id:
            c = np.array([float(v) for v in m["cog_fu"].split()])          # x, y, z voxel
            cx, cy, cz = np.round(c).astype(int)
            rx, ry, rz = np.ceil(R_MM / sp).astype(int)
            rec["near"] = float(prob[max(0, cz-rz):cz+rz+1, max(0, cy-ry):cy+ry+1, max(0, cx-rx):cx+rx+1].max())
            if gt is not None and (gt == int(lid)).any():
                rec["in_gt"] = float(prob[gt == int(lid)].max())
            rec["dist"] = float(np.linalg.norm((np.array(gidx[::-1]) - c) * sp))
        out.append(rec)

print(f"\n{'pid':<11}{'lid':>4} {'type':<20}{'topology':<15}{'vol':>7}{'found':>6}"
      f"{'max in GT':>10}{'max<=10mm':>10}{'global max':>11}{'its dist mm':>12}")
for x in out:
    print(f"{x['pid']:<11}{x['lid']:>4} {x['type'][:19]:<20}{x['topo']:<15}{x['vol']:>7.0f}{str(x['found']):>6}"
          f"{x['in_gt']:>10.3f}{x['near']:>10.3f}{x['gmax']:>11.3f}{x['dist']:>12.1f}")

exist = [x for x in out if not np.isnan(x["near"])]
gone = [x for x in out if x["topo"] == "DISAPPEARING"]
print("\nIf we lowered the threshold from 0.5 to t:")
print(f"{'t':>5}{'existing lesions found near truth':>36}{'disappearing lesions given a mask (FP)':>42}")
for t in (0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
    rescued = sum(x["near"] >= t for x in exist)
    fp = sum(x["gmax"] >= t for x in gone)
    print(f"{t:>5}{f'{rescued}/{len(exist)}':>36}{f'{fp}/{len(gone)}':>42}")
