# Parasite-induced mortality model for Yukon Chinook

This file describes the code and data needed to reproduce the analyses in the manuscript "Disease-associated mortality drives reduction in Yukon River Chinook salmon escapement: a novel method for quantifying the negative impacts of ``misfit'' parasites to improve fisheries management".  The directories and files are described below.

To run the any of the code provided, first install the anaconda environment given by the `environment.yml` file. Instructions on how to install an Anaconda environment from a `environment.yml` file are given [here](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html).

`data/`: 

- `Ichthyophonus_Yukon_Chinook_2021_2024.csv`: This is the raw data that is available at https://doi.org/10.7944/P92U48S6.  Metadata is provided in this
	repository as well.
- `split_data.py`: This script takes in `Ichthyophonus_Yukon_Chinook_2021_2024.csv` and splits it by site and year. This puts it in the format we use for the subsequent analyses.
- The subset of data used for the analyses described in the paper are included in the folders `2022`, `2023`, and `2024`. 

`code/`:

- `pihm_functions.py`:  Contains the functions needed to estimate parasite-induced mortality. Functions are described in this Python file.
- `mcmc_pihm_analysis_both_sites.py`: Script that fits the parasite-induced mortality models to the data. NOTE: This script should be run first before the `*.ipynb` file.
- `manuscript_analysis_figures.ipynb`: Jupyter notebook that replicates plots and analyses given in the manuscript.

`results/`:

- Folder holds the results from the scripts.  This will be populated once `mcmc_pihm_analysis_both_sites.py` and `manuscript_analysis_figures.ipynb` are run. 
