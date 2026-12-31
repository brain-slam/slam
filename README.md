# Surface anaLysis And Modeling (Slam)
<!-- ALL-CONTRIBUTORS-BADGE:START - Do not remove or modify this section -->
[![All Contributors](https://img.shields.io/badge/all_contributors-4-orange.svg?style=flat-square)](#contributors-)
<!-- ALL-CONTRIBUTORS-BADGE:END -->

[![Build Status](https://travis-ci.org/gauzias/slam.svg?branch=master)](https://travis-ci.org/gauzias/slam) 
[![Coverage Status](https://coveralls.io/repos/github/gauzias/slam/badge.svg?branch=master)](https://coveralls.io/github/gauzias/slam?branch=master)

Slam is an open source python package dedicated to the representation of 
neuroanatomical surfaces stemming from MRI data in the form of triangular meshes and to their processing and analysis.
Slam is an extension of [Trimesh](https://github.com/mikedh/trimesh), an open source python package dedicated to triangular meshes processing.

## Installation for users
pip install brain-slam

## Main Features

   Look at the [doc](https://brain-slam.github.io/slam) for a complete overview of available features! 
   
+ ``io``: read/write gifti (and nifti) file format.

+ ``generate_parametric_surfaces``: generation of parametric surfaces with random sampling.

+ ``geodesics``: geodesic distance computation using potpourri3d and networkx.

+ ``differential_geometry``: several implementations of graph Laplacian (conformal, authalic, FEM...), texture Gradient.

+ ``mapping``: several types of mapping between the mesh and a sphere, a disc...

+ ``distortion``: distortion measures between two meshes, for quantitative analysis of mapping properties.

+ ``remeshing``: projection of vertex-level information between two meshes based on their spherical representation.

+ ``vertex_voronoi``: compute the voronoi of each vertex of a mesh, usefull for numerous applications. Details can be found in: Meyer, M., et al., “Discrete differential-geometry operators for triangulated 2-manifolds,” *Visualization and Mathematics*, 1–26, 2002.

+ ``texture``: a class to manage properly vertex-level features.

+ ``curvature``: implementation of Rusinkiewicz curvature for triangular meshes (S.Rusinkiewicz, “Estimating Curvatures and Their Derivatives on Triangle Meshes,” Proceedings. 2nd International Symposium on 3D Data Processing, *Visualization and Transmission*, 2004. 3DPVT 2004., 2004, 486–93, https://doi.org/10.1109/TDPVT.2004.1335277).
Implementation of the decomposition of the principal curvatures of a mesh in ShapeIndex and curvedness, based on:
    Jan J. Koenderink & Andrea J. van Doorn, "Surface shape and curvature scales", *Image and Vision Computing*, Volume 10, Issue 8, October 1992, pp. 557-564.

+ ``topology``: tools for checking and correcting topology defects in both meshes and textures (boundary indentification, large hole closing). In particular, we implemented: Zhao, W., Gao, S., & Lin, H. (2007). A robust hole-filling algorithm for triangular mesh. *The Visual Computer*, 23(12), 987–997. https://doi.org/10.1007/s00371-007-0167-y

+ ``watershed``: implementation of watershed on triangular meshes, for more details, see: G. Auzias et al., “Deep Sulcal Landmarks: Algorithmic and Conceptual Improvements in the Definition and Extraction of Sulcal Pits,” *NeuroImage* 111 (May 2015): 12–25, https://doi.org/10.1016/j.neuroimage.2015.02.008.

+ ``sulcal_graph``: implementation of sulcal graphs, for more details, see: S. Takerkart et al., “Structural Graph-Based Morphometry: A Multiscale Searchlight Framework Based on Sulcal Pits,” *Medical Image Analysis* 35 (January 2017): 32–45, https://doi.org/10.1016/j.media.2016.04.011.

+ ``sulcal_depth``: implementations of Depth potential Function (Maxime Boucher et al., “Depth Potential Function for Folding Pattern Representation, Registration and Analysis,” *Medical Image Analysis* 13, no. 2 (2009): 203–14, https://doi.org/10.1016/j.media.2008.09.001) and our improved version DPF* (Maxime Dieudonné et al., “Scale-Invariant Brain Morphometry: Application to Sulcal Depth,” *Computers in Biology and Medicine* 212 (August 2026): 111754, https://doi.org/10.1016/j.compbiomed.2026.111754). 

+ ``spangy``: implementations of Spectral Analysis of Gyrification, introduced in: D. Germanaud*, J. Lefevre*, et al., "Larger is twistier: Spectral Analysis of Gyrification (SPANGY) applied to adult brain size polymorphism," *NeuroImage*, 63(3), 1257–1272, 2012.

+ ``surface_profiling``: implementation of surface profiling as detailed in: Tianqi Song et al., “Ensemble Learning for the Detection of Pli-de-Passages in the Superior Temporal Sulcus,” *NeuroImage* 265 (January 2023): 119776, https://doi.org/10.1016/j.neuroimage.2022.119776 and Kaiming Li et al., “Gyral Folding Pattern Analysis via Surface Profiling,” *NeuroImage* 52, no. 4 (2010): 1202–14, https://doi.org/10.1016/j.neuroimage.2010.04.263.

+ ``plot``: extension of plotly to visualize slam objects

## News in last release

+ Major update of all modules, unitest and examples using Claude Sonnet 4.6
+ Each module is now properly documented, and comes now with a series of examples
+ potpourri3d is now used for computing geodesic distances in every modules
+ Deep update of the watershed algorithm that impact many aspects, more details coming
+ Acceleration of the watershed algorithm by using potpourri3d for computing geodesic distances
+ Acceleration of the computation of the vertex voronoi that is used in many algorithms

## For contributors

### Code of conduct
The very first thing to do before contributing is to read our 
[Code of conduct](CODE_OF_CONDUCT.md).

### Have a look at the github project!
We are using a github project to organize the code development and maintenance:
https://github.com/orgs/brain-slam/projects/1

If you are interested in contributing, please first have a look at it and contact us by creating a new issue.

### Contributors Installation
#### Prerequisites
1. [Create an account](https://github.com/) on Github if you do not already have one
2. Sign in GitHub and fork  the [slam GitHub repository](https://github.com/brain-slam/slam)
3. We highly recommend to rely on a (conda) virtual environment as provided by miniconda.
 See [miniconda installation instructions](https://docs.conda.io/en/latest/miniconda.html)  if you do not already have one. 
 Then create a virtual environment by typing the following lines in a terminal:
  ```
    conda create -q -n slam python=3.12
    conda activate slam
  ``` 
 This creates an empty conda virtual environment with Python 3.8 and basic packages
  (e.g. pip, setuptools) and make it the default python environment.
#### Installation
1. Clone your personal slam fork in your current local directory
    ```# replace <username> by your Github login 
    git clone https://github.com/<username>/slam
    ```
2. Perform a full slam installation in editable mode
   ```
    pip install -e .['dev']
   ```
5. Set upstream repository to keep your clone up-to-date
   ```
    git remote add upstream https://github.com/brain-slam/slam.git
   ```
You are now ready to modify slam code and submit a pull request

## Dependencies 
These dependencies, whether mandatory or optional, are managed automatically and transparently for the user during the installation phase and are listed here for the sake of completeness.

### Mandatory
In order to work fine, slam requires:

+ a Python 3.12 installation
+ setuptools
+ pip 
+ numpy 
+ scipy 
+ cython 
+ trimesh 
+ nibabel
+ networkx
+ potpourri3d

    
### Optional dependencies, for complete usage of Trimesh

+ rtree
+ shapely
   

## Hall of fame

All contributions are of course much welcome!
In addition to the global thank you to all contributors to this project, a special big thanks to:

. https://github.com/alexpron and https://github.com/davidmeunier79 for their precious help for setting up continuous integration tools.

. https://github.com/EtienneCmb for his help regarding visualization and Visbrain (https://github.com/EtienneCmb/visbrain).

. https://github.com/aymanesouani for his implementation of a very nice curvature estimation technique.

. https://github.com/Anthys for implementing the curvature decomposition and many unitests

.  to be continued...




## Contributors ✨

Thanks goes to these wonderful people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tr>
    <td align="center"><a href="https://alexpron.github.io/"><img src="https://avatars0.githubusercontent.com/u/45215023?v=4" width="100px;" alt=""/><br /><sub><b>alexpron</b></sub></a><br /><a href="#maintenance-alexpron" title="Maintenance">🚧</a> <a href="#projectManagement-alexpron" title="Project Management">📆</a> <a href="#ideas-alexpron" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/gauzias/slam/commits?author=alexpron" title="Code">💻</a></td>
    <td align="center"><a href="https://sites.google.com/site/julienlefevreperso/"><img src="https://avatars2.githubusercontent.com/u/19426328?v=4" width="100px;" alt=""/><br /><sub><b>JulienLefevreMars</b></sub></a><br /><a href="https://github.com/gauzias/slam/commits?author=JulienLefevreMars" title="Code">💻</a> <a href="https://github.com/gauzias/slam/commits?author=JulienLefevreMars" title="Documentation">📖</a> <a href="#example-JulienLefevreMars" title="Examples">💡</a> <a href="#ideas-JulienLefevreMars" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/gauzias/slam/commits?author=JulienLefevreMars" title="Tests">⚠️</a></td>
    <td align="center"><a href="https://github.com/tianqisong0117"><img src="https://avatars2.githubusercontent.com/u/47243851?v=4" width="100px;" alt=""/><br /><sub><b>Tianqi SONG</b></sub></a><br /><a href="https://github.com/gauzias/slam/commits?author=tianqisong0117" title="Code">💻</a> <a href="#example-tianqisong0117" title="Examples">💡</a> <a href="#ideas-tianqisong0117" title="Ideas, Planning, & Feedback">🤔</a></td>
    <td align="center"><a href="https://github.com/EtienneCmb"><img src="https://avatars3.githubusercontent.com/u/15892073?v=4" width="100px;" alt=""/><br /><sub><b>Etienne Combrisson</b></sub></a><br /><a href="https://github.com/gauzias/slam/commits?author=EtienneCmb" title="Code">💻</a> <a href="#tool-EtienneCmb" title="Tools">🔧</a></td>
  </tr>
</table>

<!-- markdownlint-enable -->
<!-- prettier-ignore-end -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind welcome!
