# When News Moves Value — replication package

Synthetic difference-in-differences study of NVIDIA's November 2026 leadership crisis
(DKU Signature Work, Feiyu Li; mentor: Luyao Zhang).

All code and data are in the `nvidia-news-sdid` folder. To reproduce every number and figure
(about 4 minutes, no API keys or AI tools needed):

    cd nvidia-news-sdid
    pip install -r requirements.txt
    bash run_all.sh

Or run it in Google Colab (Runtime → Run all):
https://colab.research.google.com/github/24hours68435790-cmd/nvidia-news-sdid/blob/main/nvidia-news-sdid/notebooks/reproduce_in_colab.ipynb

`nvidia-news-sdid/README.md` maps every table and figure in the manuscript to the script,
input file and output file that produce it.
