import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

"""
Split the USFWS data into the site and year specific files to be used with 
existing model scripts
"""

dat = pd.read_csv("Ichthyophonus_Yukon_Chinook_2021_2024.csv")

years = [2022, 2023, 2024]
site_map = {'Rapids': 'rampart', 'Pilot': 'pilot', 
            'Eagle': 'eagle', 'FortYukon': 'fortyukon'}

# Rename locations
dat = dat.assign(Site = lambda x: x.Site.map(site_map))

# Make the year directories
[os.makedirs(f"{x}", exist_ok=True) for x in years]

for year in years:

    tdat = dat.query("Year == {0}".format(year))

    sites = tdat.Site.unique()

    for site in sites:

        ttdat = tdat.query("Site == '{0}'".format(site))

        # Extract key columns
        trim_dat = ttdat[['Site', 'FishNumber', 
                          'StockCountry', 'HistoDensity', 
                          'HistoDensityAdj', 'QpcrDensity']]

        rename_map = {'Site': 'site', 
                      'FishNumber': 'fish_number',
                      'HistoDensity': 'histo_schizont_per_mm3', 
                      'HistoDensityAdj': 'histo_schizont_per_mm3_adj',
                      'QpcrDensity': 'copies_per_mg_with_LOQ',
                      'StockCountry': 'origin'}

        # Rename columns and save files
        trim_dat = trim_dat.rename(columns=rename_map).reset_index(drop=True)
        trim_dat.to_csv(os.path.join(".", f"{year}", f"{site}{year}.csv"), 
                        index=False)


