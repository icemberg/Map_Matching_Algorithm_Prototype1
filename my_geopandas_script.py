import geopandas
import numpy as np
from geodatasets import get_path

path_to_data = get_path("nybb")
gdf = geopandas.read_file(path_to_data)
"""


gdf = gdf.set_index("BoroName")
print(gdf)


print(gdf["area"])
print(gdf)

gdf["boundary"] = gdf.boundary
print(gdf["boundary"])


print(gdf["centroid"])
"""
gdf["centroid"] = gdf.centroid
first_point = gdf["centroid"].iloc[0]
gdf["distance"] = gdf["centroid"].distance(first_point)
#print(gdf["distance"])
gdf["area"] = gdf.area

gdf.plot("area", legend=True)

gdf.explore("area", legend=False)