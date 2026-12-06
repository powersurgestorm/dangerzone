import json, sys
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# Usage: python biodiversity_updated.py path/to/2025_Illinois_Deer_Accident_Data.(csv|xlsx)
path = sys.argv[1] if len(sys.argv) > 1 else '2025_Illinois_Deer_Accident_Data.csv'
EARTH_MILES = 3958.8

print('Loading IDOT 2025 deer crash data...')
df = pd.read_excel(path) if path.endswith('.xlsx') else pd.read_csv(path)
df = df.dropna(subset=['TSCrashLatitude', 'TSCrashLongitude', 'CrashDateTime']).copy()

# Severity weight (94.9% of crashes are property-damage only, so this mostly breaks ties)
severity_weights = {
    'K-Fatal crash': 5.0,
    'A-Incapacitating injury crash': 3.5,
    'B-Non-incapacitating injury crash': 2.0,
    'C-Injury reported, not evident crash': 1.5,
    '0-Property damage crash': 1.0,
}
df['severity_weight'] = df['CrashInjurySeverity'].map(severity_weights).fillna(1.0)

# Road weight: interstates 1.0, everything else 1.5.
# (Rural vs urban is NOT distinguished here. To boost rural roads only, test for 'Rural' in ClassOfTrafficway.)
df['road_weight'] = np.where(
    df['ClassOfTrafficway'].str.contains('Interstate', case=False, na=False), 1.0, 1.5)
df['base_risk'] = df['severity_weight'] * df['road_weight']

# DBSCAN: crashes within 0.5 mi chain together; at least 5 crashes make a cluster
coords = np.radians(df[['TSCrashLatitude', 'TSCrashLongitude']].values)
df['cluster'] = DBSCAN(eps=0.5 / EARTH_MILES, min_samples=5,
                       algorithm='ball_tree', metric='haversine').fit(coords).labels_
clusters = df[df['cluster'] != -1]

def miles_from(lat, lon, lat0, lon0):
    la, lo, la0, lo0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((la - la0) / 2) ** 2 + np.cos(la) * np.cos(la0) * np.sin((lo - lo0) / 2) ** 2
    return EARTH_MILES * 2 * np.arcsin(np.sqrt(a))

danger_zones = []
for cid, g in clusters.groupby('cluster'):
    lat, lon = g['TSCrashLatitude'].mean(), g['TSCrashLongitude'].mean()

    # FIX 1: radius fits the cluster (90th-percentile distance, clamped to 0.5-1.5 mi)
    dist = miles_from(g['TSCrashLatitude'].values, g['TSCrashLongitude'].values, lat, lon)
    radius = float(np.clip(np.percentile(dist, 90), 0.5, 1.5))

    # FIX 2: peak hours need 2+ crashes in that hour; otherwise flag as low-confidence
    counts = g['CrashTimeHour'].dropna().astype(int).value_counts()
    solid = counts[counts >= 2]
    reliable = len(solid) > 0
    peaks = (solid if reliable else counts).head(4).index.tolist()

    road = g['HighwayOrStreetName'].mode()
    danger_zones.append({
        'zone_id': int(cid),
        'lat': round(float(lat), 6),
        'lon': round(float(lon), 6),
        'radius_miles': round(radius, 2),
        'crash_count': int(len(g)),
        'zone_risk_score': round(float(g['base_risk'].sum()), 2),
        'local_peak_hours': [int(h) for h in peaks],
        'peaks_reliable': bool(reliable),
        'primary_road': str(road[0]) if not road.empty else 'Local Road',
    })

danger_zones.sort(key=lambda z: z['zone_risk_score'], reverse=True)
with open('danger_zones.json', 'w') as f:
    json.dump(danger_zones, f, indent=2)
print(f'Generated {len(danger_zones)} danger zones covering {int(clusters.shape[0])} of {len(df)} crashes.')

try:
    import folium
    m = folium.Map(location=[40.0, -89.0], zoom_start=7)
    for rank, z in enumerate(danger_zones, 1):
        color = 'red' if z['zone_risk_score'] >= 30 else 'orange' if z['zone_risk_score'] >= 15 else 'gold'
        folium.Circle([z['lat'], z['lon']], radius=z['radius_miles'] * 1609.34, color=color, fill=True,
                      fill_opacity=0.45, tooltip=f"#{rank} {z['primary_road']}",
                      popup=f"<b>#{rank}: {z['primary_road']}</b><br>Crashes in cluster: {z['crash_count']}<br>"
                            f"Score: {z['zone_risk_score']}<br>Peak hours: {z['local_peak_hours']}").add_to(m)
    m.save('deer_danger_map.html')
except ImportError:
    print('folium not installed; skipped map.')
