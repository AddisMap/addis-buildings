# Addis buildings

Textured 3D models of buildings along the main streets of Bole, Addis Ababa, made from street photos on [Mapillary](https://www.mapillary.com) and outlines from [OpenStreetMap](https://www.openstreetmap.org).

See them in use: [Addis Racer](https://addis-racer.page.et/), a car racing game in the browser.

![Nine of the houses](preview.jpg)

| | |
|---|---|
| `houses/*.glb` | 54 single houses: closed blocks with photo fronts |
| `street/*.glb` | the photo fronts of 88 stretches of street, 48 m each; fronts only, no roofs or backs |
| `houses.geojson` | where everything is: outline, height, model file, photos used |
| `photos.csv` | all 1,702 photos with link, author, date and the models they went into |
| `tools/` | the scripts that made it |

## Placing the models

glTF 2.0, metres, y up: x is east, −z is north, the ground is y = 0.

Every feature in `houses.geojson` has an `origin` (longitude, latitude): the place of the model's zero point. For a house that is the middle of its outline. All street sections share one origin, 38.7820, 8.9945, so they fit together when loaded unchanged.

Scale used: 109,959 m per degree of longitude, 110,600 m per degree of latitude.

## How good is it?

Good enough for a game, a visualisation or a first impression. This is **not survey data**.

- **Houses** (`houses/`): photos were fitted onto the outline by hand. Heights are estimates. Some outlines come from the map, some were drawn by hand from photos and may be a few metres off.
- On some fronts, storeys hidden by trees or cut off by the picture edge were filled by repeating or mirroring others. Do not count windows.
- Walls nobody photographed are plain grey.
- **Street sections** (`street/`): place and height were measured from many photos (structure from motion and estimated depth), then straightened to flat walls. Balconies and other relief are flattened into the picture. Small gaps and wrong bits remain.
- Lamp posts, trees, cars and people can be part of a facade picture.
- The photos are from different years. The city changes quickly; some buildings may look different by now.
- File names of houses are working names, not official building names.

## Licences

| Part | Licence |
|---|---|
| models and pictures: `houses/`, `street/`, `preview.jpg` | [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt) |
| data: `houses.geojson`, `photos.csv`, and the outlines and heights in `tools/*.json` | [ODbL 1.0](LICENSES/ODbL-1.0.txt) |
| scripts: `tools/*.py` | [MIT](LICENSES/MIT.txt) |

If you use the models, please credit:

> Addis Buildings (map.et), CC BY-SA 4.0. Photos: Mapillary contributors (see photos.csv), CC BY-SA 4.0. Outlines: © OpenStreetMap contributors, ODbL.

The photos were changed: cropped, straightened, blended and joined. Some outlines come from [Overture Maps](https://overturemaps.org), which combines OpenStreetMap with open building footprints from Google and Microsoft.

Signs, logos and brand names visible on the facades belong to their owners. The licences above give no rights to them, and nobody shown here endorses this project.

If a picture shows something that should not be public, please open an issue.

## Tools

The scripts come out of a game project and are given as they are. They read from `cache/` and write to `public/`, relative to the folder you start them in. They cannot rebuild the data from this repository alone: they first download map data and photos, need a Mapillary access token in the file `.mapillary`, and a graphics card helps a lot. The first line of each script says what it does.

Order for the street sections: `fetch`, `fetch_overture`, `sfm`, `route`, `plan`, `depth`, `chunk`, `tidy`, `gaps`, `relief`, `world`, `airport`, `quads`, `solids`, `export`. `drive` takes the place of `sfm` and `depth` where there are only dashcam photos. `quads` puts single fronts on houses from the four corners noted in `quads.json`. `open` writes this data set.
