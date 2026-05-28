## Data Sources

This project uses two main groups of input data: Conventional Hydro-meteorological Predictors (CHP) and AlphaEarth Foundations Embeddings (AFE).

### Conventional Hydro-meteorological Predictors

The Conventional Hydro-meteorological Predictors (CHP) are derived from the public dataset available at:

https://doi.org/10.6084/m9.figshare.24591807

This dataset contains the hydrological and geospatial data required for large-scale streamflow intermittency modeling in Europe. Specifically, it includes:

* input files used to derive high-resolution runoff;
* monthly streamflow time series for 3,706 gauging stations;
* shapefiles of gauging station locations and European river reaches;
* predictor variables and target variables used to generate Random Forest models;
* river-reach shapefiles with intermittency classifications from 1981 to 2019;
* shapefiles used to generate the figures in the original study.

In this repository, CHP refers to the hydro-meteorological, topographic, land-cover, and anthropogenic predictors extracted from this dataset. These variables provide explicit physical constraints for streamflow intermittency forecasting.

### AlphaEarth Foundations Embeddings

The AlphaEarth Foundations Embeddings (AFE) are derived from the study:

**AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data**

AFE provide high-dimensional satellite-derived spatial representations of the Earth’s surface. In this project, they are used to supplement CHP by providing fine-scale spatial semantic information, including landscape, vegetation, surface-water, soil-moisture, and climate-related patterns.

By combining CHP and AFE, this repository supports multimodal streamflow intermittency forecasting that integrates explicit hydro-meteorological predictors with implicit satellite-derived spatial embeddings.
