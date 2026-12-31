"""Building footprints for the play area from Overture (OSM + open satellite-derived footprints) -> cache/overture.json"""
from common import *
import duckdb
c=duckdb.connect();c.execute("INSTALL httpfs;LOAD httpfs;INSTALL spatial;LOAD spatial;SET s3_region='us-west-2';SET threads=8;")
W,S,E,N=BBOX
r=c.execute(f"""SELECT ST_AsGeoJSON(geometry),height,num_floors,sources[1].dataset FROM read_parquet('s3://overturemaps-us-west-2/release/2026-12-16.0/theme=buildings/type=building/*',hive_partitioning=1)
 WHERE bbox.xmin BETWEEN {W} AND {E} AND bbox.ymin BETWEEN {S} AND {N}""").fetchall()
json.dump([[json.loads(a),b,d,e] for a,b,d,e in r],open('cache/overture.json','w'))
import collections;print(len(r),collections.Counter(x[3]for x in r),sum(x[1] is not None for x in r))
