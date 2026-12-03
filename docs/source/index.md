[![PyPI][pypi]][pypiLink] [![Docs][docs]][docsLink] [![Github Stars][stars]][github]

# Overview of Scarf

{ref}`Jump to installation <installation>` | {ref}`Try live code <colab>` | [Source code on Github]

:::{admonition} Scarf is in maintenance mode
[CyteArc] supersedes most of Scarf's memory-efficient analysis capabilities and provides a fast way to work with remote files.
:::

## What is Scarf

Scarf is a Python package that performs memory-efficient analysis of **single-cell genomics data**.
Using an efficient data chunking process (using [Zarr] and [Dask]) Scarf manages to perform the core
steps of single-cell genomics data analysis with very low memory consumption. Scarf's core step
is to efficiently generate a neighbourhood graph (KNN graph) of cells. This graph forms the basis for
downstream steps of the analysis thus maximizing concordance between those steps.

:::{image} _static/overview.png
:width: 75%
:align: center
:::

:::{admonition} Scarf is published
The article that describes Scarf is published in Nature Communications: [Dhapola et al., Nat Commun 13, 4616 (2022)](https://doi.org/10.1038/s41467-022-32097-3).
:::

## What does Scarf offer

- Analyze atlas scale scRNA-Seq datasets on your laptop (up to 4 million cells tested)
- Perform analysis of scATAC-Seq datasets (datasets with up to 700K cells and 1M peaks tested)
- Embed cells with UMAP, which can run in parallel, and with tSNE (SG-t-SNE-Π)
- Perform hierarchical clustering that gives interpretable cluster relationships
- Sub-sample highly representative cells using the TopACeDo method
- Perform projections of cells from one dataset onto another or integrate multiple datasets

## Why use Scarf
The following flowchart can help one decide which tool to choose with respect to the size of the data.
This flowchart assumes that you do not have access or simply do not want to use a system with large RAM
capacity. Only a few popular tools have been mentioned here, this is not an exhaustive list. 

:::{margin} **Useful references**
[Chen et. al.] benchmarked many scATAC-Seq tools for their scalability

[Luecken et. al.] benchmarked scalability of various data integration tools
:::

:::{image} _static/mermaid_why_scarf.png
:width: 75%
:align: center
:::

### Example usage scenarios
- You have generated a knockdown model of some stem cells and want to see which lineages are
  affected as a result of this perturbation. So you perform scRNA-Seq of this perturbed stem cell
  derived populations. You download an atlas-scale data available for this tissue system but the
  data is too large and can't be analyzed on your laptop. Using Scarf you can quickly generate a
  UMAP of the atlas scale data and visualize all the author annotated clusters. Now you can project
  your perturbed population over this map to check how the heterogeneity has been affected due the
  perturbation.
  
- There is an atlas-scale (say more than 500K cells) dataset available for some embryonic
  tissue. You want to redo the cell trajectory analysis with a new and promising tool that just came
  out on Bioarxiv. However, the dataset is too large to be analyzed on your laptop. Using Scarf, you
  can perform clustering on the data on your laptop and run Scarf's cell downsampling algorithm to
  select the most representative cells from the clusters of your interest. You can then use this
  downsampled data and run the trajectory analysis on it.

## When not to use Scarf
Scarf lacks many methods that other tools provide, because a method is added to Scarf only when it can run memory efficiently.

[pypi]: https://img.shields.io/pypi/v/scarf.svg
[pypiLink]: https://pypi.org/project/scarf
[docs]: https://readthedocs.org/projects/scarf/badge/?version=latest
[docsLink]: https://scarf.readthedocs.io
[stars]: https://img.shields.io/github/stars/NygenAnalytics/scarf?style=social
[github]: https://github.com/NygenAnalytics/scarf
[Source code on Github]: https://github.com/NygenAnalytics/scarf
[CyteArc]: https://github.com/NygenAnalytics/CyteArc
[Zarr]: http://zarr.readthedocs.io
[Dask]: http://dask.org
[Chen et. al.]: https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1854-5
[Luecken et. al.]: https://www.biorxiv.org/content/10.1101/2020.05.22.111161v2.full
