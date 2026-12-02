"""Open each PNG and rendered PDF page and compare an independent redraw."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from geoviz.export import file_digest, write_json


def read_manifest(root):
    return json.loads((root/"manifests/FIGURE_MANIFEST.json").read_text())


def small_image(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((900, 880), Image.Resampling.LANCZOS)
    return rgb


def preview_sheet(previews, path, start_index):
    cols, rows = 2, (len(previews) + 1) // 2
    width, height = 670, 540
    sheet = Image.new("RGB", (cols*width,rows*height), "#edf0f2")
    text = ImageDraw.Draw(sheet)
    for i,(name, image) in enumerate(previews):
        left, top = (i%cols)*width,(i//cols)*height
        picture=image.copy()
        picture.thumbnail((width-20,height-31),Image.Resampling.LANCZOS)
        sheet.paste(picture,(left+(width-picture.width)//2,top+24+(height-24-picture.height)//2))
        text.text((left+12,top+7),f"{start_index+i+1:02d}  {name}",fill="black")
    sheet.save(path)


def inspect(root, preview_dir):
    preview_dir.mkdir(parents=True, exist_ok=True)
    records, previews = [], []
    manifest = read_manifest(root)
    with tempfile.TemporaryDirectory(prefix="geoviz_pdf_inspect_") as temporary:
        target=Path(temporary)/"page"
        for plates in manifest.values():
            for plate in plates:
                if plate["status"] != "RENDERED":
                    continue
                path=root/plate["path"]
                subprocess.run(["pdftoppm","-f","1","-l","1","-scale-to","880","-singlefile","-png",str(path.with_suffix(".pdf")),str(target)],
                               check=True,capture_output=True)
                with Image.open(path.with_suffix(".png")) as image:
                    png=small_image(image)
                with Image.open(target.with_suffix(".png")) as image:
                    pdf=image.convert("RGB")
                original=np.asarray(png)
                rendered=np.asarray(pdf.resize(png.size,Image.Resampling.BILINEAR))
                fra=float((original.min(axis=2)<236).mean())
                if fra<=.001 or float((rendered.min(axis=2)<236).mean())<=.001:
                    raise ValueError(f"Empty figure rendering: {path}")
                records.append({"path":plate["path"],"png_sha256":file_digest(path.with_suffix(".png")),
                                "pdf_sha256":file_digest(path.with_suffix(".pdf")),"nonwhite_png_fraction":fra,
                                "mean_png_pdf_preview_delta_255":float(np.abs(original.astype(float)-rendered).mean()),
                                "whole_png_decoded":True,"pdf_page_rendered":True})
                previews.append((path.name, png, pdf))
    for start in range(0,len(previews),6):
        batch=previews[start:start+6]
        for fmt, array in (("png",1),("pdf",2)):
            preview_sheet([(item[0],item[array]) for item in batch],preview_dir/f"{fmt}_plates_{start//6+1:02d}.png",start)
    return records


def compare(root, other):
    data=[]
    prior, current=read_manifest(root), read_manifest(other)
    keys_by_id={"P06":("axis","section_index","limits_km_s","support","display_axis_limits_km"),"P12":("camera","labels","regions","seed")}
    for key, expected in keys_by_id.items():
        for latter in current[key]:
            a=next(x for x in prior[key] if Path(x["path"]).name==Path(latter["path"]).name)
            for name in expected:
                left, right = a[name], latter[name]
                if name == "camera":
                    left, right = ([{k:v for k,v in scene.items() if k not in {"render_window","renderer"}} for scene in views]
                                   for views in (left,right))
                if left!=right:
                    raise ValueError(f"Independent redraw changed {key} metadata: {name}")
            previous_inputs, current_inputs = a["input_hashes"], latter["input_hashes"]
            common = set(previous_inputs)&set(current_inputs)
            if not common or any(previous_inputs[k] != current_inputs[k] for k in common):
                raise ValueError(f"Independent redraw changed {key} input hashes")
            with Image.open(root/(a["path"]+".png")) as left, Image.open(other/(latter["path"]+".png")) as right:
                mean=float(np.abs(np.asarray(left.convert("RGB"), dtype=np.int16)-np.asarray(right.convert("RGB"), dtype=np.int16)).mean())
            data.append({"figure":a["path"], "inputs_in_common":len(common),"same_frozen_view":True,"mean_png_delta_255":mean,
                         "renderers_match": [x.get("renderer") for x in a.get("camera", [])] ==
                                            [x.get("renderer") for x in latter.get("camera", [])]})
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--preview-dir",type=Path,required=True)
    parser.add_argument("--redraw-dir",type=Path)
    args=parser.parse_args()
    result={"figure_access":inspect(args.output_dir,args.preview_dir)}
    if args.redraw_dir is not None:
        result["independent_redraw"] = compare(args.output_dir,args.redraw_dir)
    write_json(args.output_dir/"manifests/FIGURE_REVIEW_RECEIPT.json",result)


if __name__=="__main__":
    main()
