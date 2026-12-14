import json
from pathlib import Path

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}

cells = [
    md("# DentalVision AI\n\nTooth numbering (FDI) and abnormality detection on DENTEX panoramic radiographs.\n\n"
       "**Research prototype. Not for diagnosis or treatment.** DENTEX is CC BY-NC-SA 4.0 (non-commercial)."),
    code("!pip install -q ultralytics huggingface_hub"),
    code("%%writefile dentalvision.py\n" + Path("dentalvision.py").read_text()),
    code("""import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

temp = Path('/kaggle/temp')
archive = hf_hub_download('ibrahimhamamci/DENTEX', 'DENTEX/training_data.zip', repo_type='dataset',
                          local_dir=temp / 'download')
with zipfile.ZipFile(archive) as z:
    wanted = [n for n in z.namelist() if 'enumeration' in n.lower()]  # the two labelled subsets we use
    z.extractall(temp / 'dentex', members=wanted)
print(len(wanted), 'files extracted')
for p in sorted((temp / 'dentex').rglob('*.json')):
    print(p)
Path(archive).unlink()"""),
    code("!python dentalvision.py --data /kaggle/temp/dentex --work /kaggle/temp/work --results /kaggle/working/results"),
    code("!cd /kaggle/working && zip -qr dentalvision_results.zip results && ls -lh dentalvision_results.zip"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
Path("dentalvision-ai.ipynb").write_text(json.dumps(nb, indent=1))
