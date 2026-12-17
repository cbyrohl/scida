---
hide: [toc]
---

# Cookbooks

Explore a worked example in your browser or download the Jupyter notebook to run it with your own data.
For a guided introduction, start with [scida on TNGLab](TNGLab/scida.ipynb).

<div class="grid cards cookbook-gallery" markdown>

-   **[Scida on TNGLab](TNGLab/scida.ipynb)**

    ---

    ![Gas mass surface density across the simulation box](TNGLab/projection.png)

    Explore a galaxy catalog, then project gas particles onto a map of surface density.

    [Open notebook →](TNGLab/scida.ipynb)
    { .cookbook-link }

-   **[TNG-Cluster](TNG-Cluster/basic.ipynb)**

    ---

    ![Projected dark matter particle counts around a cluster](TNG-Cluster/projection.png)

    Use Dask on a Slurm cluster to map dark matter across the simulation and zoom in on one target.

    [Open notebook →](TNG-Cluster/basic.ipynb)
    { .cookbook-link }

-   **[Black hole accretion](GRMHD/equatorial-density.ipynb)**

    ---

    ![Equatorial gas density at two consecutive simulation times](GRMHD/equatorial-density-preview.gif)

    Read GRMHD dumps with scida’s generic HDF5 loader and animate gas density in the equatorial plane. *(Exploratory)*

    [Open notebook →](GRMHD/equatorial-density.ipynb)
    { .cookbook-link }

</div>

## Data access

[TNGLab](../supported_data.md#tnglab) hosts TNG data and provides a Jupyter environment with scida.
The TNG-Cluster example requires access to the simulation files and a Slurm cluster.
The GRMHD notebook links to public simulation data.
