(colab)=
# Run tutorials on Google Colab

Google Colab runs notebooks on Google's servers, so you can try Scarf without installing anything on your computer. Each link on this page opens one tutorial of this documentation in Colab.

## Install Scarf in the notebook

Add a cell with this line at the top of the notebook, and run it before any other cell:

```
!pip install "scarf[extra,leiden,harmony,tsne]"
```

If Colab asks to restart the session when the installation ends, restart it and run the remaining cells.

## Colab links

### Basic pipelines

- [Workflow for scRNA-Seq data](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/basic_tutorial_scRNAseq.ipynb)
- [Workflow for scATAC-Seq data](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/basic_tutorial_scATACseq.ipynb)

### Multi-omics/Multimodal analysis

- [Transcriptome + Surface Proteome](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/multiple_modalities.ipynb)

### Data integration tutorials

- [Integration through projection](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/data_projection.ipynb)
- [Merging samples and datasets](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/merging_datasets.ipynb)

### Trajectory analysis tutorials

- [Pseudotime dynamics](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/pseudotime_dynamics.ipynb)

### Vignettes

- [Data organization in Scarf](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/zarr_explanation.ipynb)
- [Data import and export](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/download_conversion.ipynb)
- [Automated cell downsampling](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/cell_subsampling_tutorial.ipynb), which also needs the packages in {ref}`topacedo_installation`
- [Estimate cell-cycle phases](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/cell_cycle.ipynb)
- [Find regulons and their activity](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/regulons.ipynb)
- [Exploring MNIST dataset](https://colab.research.google.com/github/NygenAnalytics/scarf/blob/master/docs/source/vignettes/mnist.ipynb)
