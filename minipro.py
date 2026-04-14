import gpxpy
import gpxpy.gpx
import pandas as pd
import osmnx as ox
import geopandas as gpd
from shapely.geometry import Point
import folium
from folium.plugins import MarkerCluster
import geopandas as gpd
from shapely.geometry import LineString

# Step 1: Parse GPX File
def parse_gpx(file_path):
    with open(file_path, 'r') as gpx_file:
        gpx = gpxpy.parse(gpx_file)

    data = []
    for track in gpx.tracks:
        for segment in track.segments:
            for point in segment.points:
                data.append({
                    'latitude': point.latitude,
                    'longitude': point.longitude,
                    'time': point.time
                })
    return pd.DataFrame(data)

def plot_gpx_data(gpx_df, map_title="Original GPX Data"):
    # Create a base map
    base_map = folium.Map(location=[gpx_df['latitude'].mean(), gpx_df['longitude'].mean()], zoom_start=14)

    # Add markers for GPS points
    marker_cluster = MarkerCluster().add_to(base_map)
    for _, row in gpx_df.iterrows():
        folium.Marker(location=[row['latitude'], row['longitude']], popup=str(row['time'])).add_to(marker_cluster)
    
    # Add polyline for the trajectory
    folium.PolyLine(list(zip(gpx_df['latitude'], gpx_df['longitude'])), color="blue", weight=2.5).add_to(base_map)
    
    return base_map

# Step 2: Map-Matching with OSMnx
def classify_roads(gpx_df, network_type='all'):
    # Load road network for the relevant area
    central_point = (gpx_df['latitude'].mean(), gpx_df['longitude'].mean())
    graph = ox.graph_from_point(central_point, dist=3000, network_type=network_type)

    # Convert GPX points to GeoDataFrame
    gpx_df['geometry'] = gpx_df.apply(lambda row: Point(row['longitude'], row['latitude']), axis=1)
    gpx_gdf = gpd.GeoDataFrame(gpx_df, geometry='geometry', crs='EPSG:4326')

    # Project to match the graph CRS
    gpx_gdf = gpx_gdf.to_crs(crs=ox.graph_to_gdfs(graph)[0].crs)

    # Perform nearest edge lookup
    nearest_edges = ox.distance.nearest_edges(graph, gpx_gdf['geometry'].x, gpx_gdf['geometry'].y)
    edge_info = []
    for edge in nearest_edges:
        u, v, key = edge
        edge_data = graph[u][v][key]
        edge_info.append({
            'highway': edge_data.get('highway', 'unknown'),
            'road_name': edge_data.get('name', 'unknown')
        })
    return pd.concat([gpx_df, pd.DataFrame(edge_info)], axis=1)

def plot_map_matched_data(classified_data, map_title="Map-Matched Data"):
    # Create a base map
    base_map = folium.Map(location=[classified_data['latitude'].mean(), classified_data['longitude'].mean()], zoom_start=14)

    # Add markers for matched roads
    for _, row in classified_data.iterrows():
        folium.Marker(location=[row['latitude'], row['longitude']],
                      popup=f"Road: {row['road_name']}, Type: {row['highway']}").add_to(base_map)
    
    # Add polyline for the matched trajectory
    folium.PolyLine(list(zip(classified_data['latitude'], classified_data['longitude'])), color="green", weight=2.5).add_to(base_map)
    
    return base_map

# Combined Map for Comparison
def plot_comparison_map(gpx_df, classified_data, map_title="Comparison: GPX vs. Map-Matched"):
    # Create a base map
    base_map = folium.Map(location=[gpx_df['latitude'].mean(), gpx_df['longitude'].mean()], zoom_start=14)

    # Add markers and polyline for Original GPX Data
    marker_cluster_gpx = MarkerCluster().add_to(base_map)
    for _, row in gpx_df.iterrows():
        folium.Marker(location=[row['latitude'], row['longitude']],
                      icon=folium.Icon(color='blue'),
                      popup=f"Original GPS Point: {row['time']}").add_to(marker_cluster_gpx)
    folium.PolyLine(list(zip(gpx_df['latitude'], gpx_df['longitude'])), color="blue", weight=2.5, tooltip="Original GPX Path").add_to(base_map)

    # Add markers and polyline for Map-Matched Data
    marker_cluster_matched = MarkerCluster().add_to(base_map)
    for _, row in classified_data.iterrows():
        folium.Marker(location=[row['latitude'], row['longitude']],
                      icon=folium.Icon(color='green'),
                      popup=f"Matched Road: {row['road_name']}, Type: {row['highway']}").add_to(marker_cluster_matched)
    folium.PolyLine(list(zip(classified_data['latitude'], classified_data['longitude'])), color="green", weight=2.5, tooltip="Map-Matched Path").add_to(base_map)

    return base_map


# Step 3: Main Function
if __name__ == "__main__":
    # File path to the GPX file
    file_path = 'D://11529332.gpx'

    # Parse GPX file
    gpx_data = parse_gpx(file_path)
    print("GPX data parsed successfully!")

    original_map = plot_gpx_data(gpx_data)
    original_map.save('original_gpx_map.html')
    print("Original GPX map saved as 'original_gpx_map.html'.")

    # Classify roads
    classified_data = classify_roads(gpx_data)
    print("Road classification complete!")
    
    # Save results
    classified_data.to_csv('classified_roads.csv', index=False)
    print("Results saved to 'classified_roads.csv'")
    
    # Map-Matched Data
    matched_map = plot_map_matched_data(classified_data)
    matched_map.save('map_matched_map.html')
    print("Map-Matched map saved as 'map_matched_map.html'.")

    # Generate Comparison Map
    comparison_map = plot_comparison_map(gpx_data, classified_data)
    comparison_map.save('comparison_map.html')
    print("Comparison map saved as 'comparison_map.html'.")
