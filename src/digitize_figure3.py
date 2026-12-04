"""Reproduce the digitization of Bates (1996), Figure 3 (journal p. 96).

Input coordinates refer to the 1236 x 1600 scan supplied with the assignment.
The bars and curves overlap, so the centerline is read on either side of a
bar. The two end ticks calibrate the ordinate; the slight scan tilt matters.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def digitized(scan=None):
    x = np.array([419,444,470,496,523,550,576,602,628,654,680,706,732,758,785])
    baseline = 394.7 + (x-393)*.0103
    # Tops of each solid bar, including the open-ended rightmost class.
    bars = np.array([baseline[0],384,335,260,161,194,266,333,343,360,360,358,372,390,379])
    if scan is not None:
        from PIL import Image
        pixels = np.asarray(Image.open(scan).convert("L"))
        if pixels.shape != (1600,1236):
            raise ValueError("Expected the project scan of Figure 3, 1236 x 1600")
        for i, center in enumerate(x):
            # Follow the continuous dark bar up from just above the tilted axis.
            bottom = int(baseline[i])-2
            column = (pixels[125:bottom+1,center-2:center+3] < 130).sum(axis=1)
            light = np.flatnonzero(column < 3)
            bars[i] = light[-1]+126 if len(light) and column[-1]>=3 else baseline[i]
    solid = [231,290,310,321,332,340,347,352,357,362,365,369,372,375,162]
    dotted = [394,380,334,272,229,224,242,277,311,339,357,373,383,390,390]
    # The printed labels are rounded to .001. Their unrounded common spacing
    # is approximately .0026; all 14 finite cutoffs round to the printed labels.
    cut = np.arange(15)*.0026
    paper = yaml.safe_load((Path(__file__).with_name("paper_numbers.yaml")).read_text())
    series = paper["table5"]["SV_Vt_series"]
    output = pd.DataFrame({"lower":cut, "upper":np.r_[cut[1:],np.inf],
                           "reference_mean":series["alpha"]/series["beta"]})
    for key, ordinate in (("empirical",bars),("options",solid),("series",dotted)):
        output[key] = (baseline-ordinate) / 1066.0
    output["source"] = "Digitized from the scan, Bates (1996) Figure 3"
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, help="optionally re-read the black histogram bars")
    parser.add_argument("--output", type=Path, default=Path("data/paper_digitized/figure3.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    digitized(args.scan).to_csv(args.output, index=False, float_format="%.8g")
