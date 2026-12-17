# Series

!!! info


    If you want to run the code below, you need a folder containing multiple scida datasets as subfolders.
    Specify the path in load() to the base directory of the series.
    The example below uses an AREPO simulation, the TNG50-4 simulation, as a series of snapshots.
    This simulation can be downloaded from the [TNG website](https://www.tng-project.org/data/)
    or directly accessed online in the [TNGLab](https://www.tng-project.org/data/lab/).

In the tutorial section, we have only considered individual data sets.
Often data sets are given in a series (e.g. multiple snapshots of a simulation, multiple exposures in a survey).
Loading this as a series provides convenient access to all contained objects.

``` pycon
>>> from scida import load
>>> series = load("TNG50-4") #(1)!
```

1. Pass the base path of the simulation.

We can now access the individual data sets from the series object:

``` pycon
>>> series[0] #(1)!
```

1. Alias for 'series.datasets[0]'

Depending on the available metadata, we can select data sets by these.

For example, cosmological simulations usually have information about their redshift:

``` pycon
>>> snp = series.get_dataset(redshift=2.0)
>>> snp.header["Redshift"]
2.0020281392528516
```

Series metadata is cached for the ordered list of resolved snapshot paths and
the dataset class, including its mixins. Opening the same series through a
relative path or a symlink reuses its metadata. Reordering the snapshots,
selecting a subset, or using a different dataset class gets a separate cache.
The cache key is versioned. The first load after upgrading rebuilds series
metadata saved under an older key. If you edit a snapshot in place or change
the metadata cleaner under the same class name, use `overwrite_cache=True`
when constructing a `DatasetSeries` to refresh its metadata.

## Following a TNG subhalo through time

These examples use the complete TNG50-4 series, with snapshots numbered 0 through 99,
the group catalogs, and the TNG release files under `postprocessing/offsets/` and
`postprocessing/trees/SubLink/`. In this complete series, `series[n]` is snapshot
`n`. Pass the release snapshot number and the subhalo's row in that snapshot's
group catalog to `get_sublink_tree`. The method reads the selected rows eagerly
into NumPy arrays in native catalog units. Pass `fields` to limit memory use,
especially for full subtrees. Omitting it reads every field.
The first row is the selected subhalo. [TNG data specifications](https://www.tng-project.org/data/docs/specifications/)

### Stellar mass along the main progenitor branch

Follow subhalo 0 at snapshot 99 back along its main progenitor branch. Column 4
of `SubhaloMassType` gives the bound stellar mass in units of
\(10^{10}\,M_\odot/h\). Use the snapshot redshifts and the simulation cosmology
to plot this mass against the age of the Universe.

<!-- docs-test: manual Needs the TNG50-4 SubLink trees, snapshots and catalogs, plus matplotlib and illustris_python. -->
```python
import matplotlib.pyplot as plt
import numpy as np

branch = series.get_sublink_tree(
    99, 0, fields=["SnapNum", "SubfindID", "SubhaloMassType"], main_branch=True
)
cosmology = series[99].cosmology
redshifts = [series.metadata[int(n)]["redshift"] for n in branch["SnapNum"]]
age = cosmology.age(redshifts).to_value("Gyr")
stellar_mass = branch["SubhaloMassType"][:, 4] * (1e10 / cosmology.h)

fig, ax = plt.subplots()
ax.plot(age[::-1], stellar_mass[::-1])
ax.set(xlabel="Cosmic age [Gyr]", ylabel="Bound stellar mass [solar masses]")
```

### A measurement from snapshot particles

Measure the mean mass of the gas cells bound to the same galaxy at its three
latest branch entries. Each progenitor has its own catalog row, given by
`SubfindID` at its `SnapNum`. The snapshot selector uses that pair to find the
bound cells. Build each mean lazily and submit all three together so Dask
can schedule work across snapshots.

<!-- docs-test: manual Needs the TNG50-4 SubLink trees, snapshots and catalogs, plus matplotlib and illustris_python. -->
```python
import dask

means = []
for n, subfind_id in zip(branch["SnapNum"][:3], branch["SubfindID"][:3]):
    snapshot = series[int(n)]
    bound = snapshot.return_data(subhaloID=int(subfind_id))
    mass = bound["PartType0"]["Masses"].to("Msun").magnitude
    means.append(mass.mean())

mean_cell_mass = dask.compute(*means)

fig, ax = plt.subplots()
ax.plot(age[:3][::-1], mean_cell_mass[::-1], "o-")
ax.set(xlabel="Cosmic age [Gyr]", ylabel="Mean bound gas cell mass [solar masses]")
```

### Counting mergers

Load the full progenitor subtree to include secondary branches. For each
descendant with \(k\) direct progenitors, count \(k-1\) mergers. Omit the
root row since its own descendant lies outside this subtree.

<!-- docs-test: manual Needs the TNG50-4 SubLink trees, snapshots and catalogs, plus matplotlib and illustris_python. -->
```python
tree = series.get_sublink_tree(99, 0, fields="DescendantID")
_, progenitors = np.unique(tree["DescendantID"][1:], return_counts=True)
mergers_in_tree = int((progenitors - 1).sum())
```

For a stellar mass ratio threshold along the main branch, the optional
`illustris_python` package provides `numMergers`. It uses the peak stellar
mass along each progenitor's main branch. Supply the full subtree so that
the secondary progenitors and their mass histories are available. [TNG SubLink analysis routines](https://github.com/illustristng/illustris_python/blob/master/illustris_python/sublink.py)

<!-- docs-test: manual Needs the TNG50-4 SubLink trees, snapshots and catalogs, plus matplotlib and illustris_python. -->
```python
from illustris_python.sublink import numMergers

tree = series.get_sublink_tree(
    99, 0, fields=["SubhaloID", "FirstProgenitorID", "NextProgenitorID",
                   "MainLeafProgenitorID", "SubhaloMassType"]
)
major_mergers_on_main_branch = numMergers(tree, minMassRatio=0.25, massPartType="stars")
```
