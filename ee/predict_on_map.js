/**
 * Crop map from the Vertex AI U-Net (crop_mapping_gcp), for the Earth Engine Code Editor.
 *
 * 1. Select Cloud project project-8782434a-5e8c-41a0-b18 (project picker, top right).
 * 2. Set ENDPOINT to the path printed by `make endpoint`, VERSION to the deployed registry alias.
 * 3. Run. The map opens at zoom 14 over REGION. The prediction layers only show at zoom >= 14:
 *    the model runs on 10 m pixels, so a zoomed-out view would request thousands of tiles.
 * 4. Tasks tab: run "unet_ee_<region>_<version>". Download the GeoTIFF from Drive (folder
 *    cropmap_ee) into data/ee/, then:  make parity EE=data/ee/unet_ee_<region>_<version>.tif
 *
 * Inputs: the exported training rasters, ingested as assets by `make ee-assets`, so the model
 * sees exactly the bands it was trained and evaluated on. INPUT = 'composite' is for running
 * anywhere else, once buildComposite() reproduces the original export recipe.
 */

var PROJECT = 'project-8782434a-5e8c-41a0-b18';
var ENDPOINT = 'projects/project-8782434a-5e8c-41a0-b18/locations/us-central1/endpoints/5229695665877024768';
var VERSION = 'v0-2-0';          // registry alias of the deployed model (`make serving-status`; names only)
var REGION = 'in_lafayette';     // ia_ames | il_champaign | mn_mankato | ne_mead | in_lafayette
var INPUT = 'asset';             // 'asset' (exact training inputs) | 'composite'
var MIN_ZOOM = 14;

// The 21 model inputs, in training order: <feature>_<period>, export scale (x1e4).
var FEATURES = ['b2', 'b3', 'b4', 'b8', 'b11', 'b12', 'ndvi'];
var PERIODS = ['p1', 'p2', 'p3'];
var BANDS = [];
PERIODS.forEach(function (p) { FEATURES.forEach(function (f) { BANDS.push(f + '_' + p); }); });

var CLASSES = ['other', 'corn', 'soybean'];
var PALETTE = ['257de0', 'f47230', '00b894'];   // same class colours as reports/figures
var WRONG = 'dc3c3d';

// Pixel grid of the training rasters: EPSG:5070, 10 m, origin offset 5 m from the default grid.
var GRID = ee.Projection('EPSG:5070', [10, 0, 5, 0, -10, 5]);
var EXTENTS = {   // top-left corner (m) and size (px) of each exported region raster
  ia_ames:      {x0: 193935,  y0: 2120845, w: 1016, h: 1032},
  il_champaign: {x0: 651755,  y0: 1926045, w: 1067, h: 1086},
  mn_mankato:   {x0: 158455,  y0: 2354595, w: 1016, h: 1026},
  ne_mead:      {x0: -45745,  y0: 2026555, w: 995,  h: 1013},
  in_lafayette: {x0: 752825,  y0: 1978935, w: 1080, h: 1098}
};

function regionRect(name) {
  var e = EXTENTS[name];
  return ee.Geometry.Rectangle([e.x0, e.y0 - 10 * e.h, e.x0 + 10 * e.w, e.y0], 'EPSG:5070', false);
}

function buildComposite(geometry) {
  throw new Error('buildComposite() must reproduce the original cornbelt_*_2024 export recipe ' +
    '(Sentinel-2 SR dates for p1/p2/p3, cloud masking, compositing, x1e4 scale, band names). ' +
    'Use INPUT = "asset" until then.');
}

var footprint = regionRect(REGION);
var features, label = null;
if (INPUT === 'asset') {
  var src = ee.Image('projects/' + PROJECT + '/assets/cropmap/cornbelt_' + REGION + '_2024');
  features = src.select(BANDS).toFloat();
  label = src.select('label');
} else {
  features = buildComposite(footprint);
}
var hasData = features.reduce(ee.Reducer.anyNonZero());   // no-data corners: every band is 0

var model = ee.Model.fromVertexAi({
  endpoint: ENDPOINT,
  inputTileSize: [64, 64],
  inputOverlapSize: [16, 16],      // 96x96 px per request, ~1.03 MB < 1.5 MB maxPayloadBytes default
  proj: GRID,
  fixInputProj: true,
  outputBands: {probs: {type: ee.PixelType.float(), dimensions: 1}}
});
var probs = model.predictImage(features);                 // per pixel: [other, corn, soybean]
var predicted = probs.arrayArgmax().arrayGet([0]).toByte().rename('class').updateMask(hasData);
var confidence = probs.arrayReduce(ee.Reducer.max(), [0]).arrayGet([0])
    .rename('confidence').updateMask(hasData);

// ---- map ----
Map.setOptions('HYBRID');
Map.centerObject(footprint, MIN_ZOOM);
Map.addLayer(features.select(['b4_p2', 'b3_p2', 'b2_p2']).updateMask(hasData),
             {min: 0, max: 2500}, 'Sentinel-2 true colour (p2)');
if (label) {
  Map.addLayer(label.updateMask(label.neq(255)), {min: 0, max: 2, palette: PALETTE}, 'Label (CDL-derived)', false);
}
var modelLayers = [
  ui.Map.Layer(predicted, {min: 0, max: 2, palette: PALETTE}, 'U-Net ' + VERSION + ' (Vertex AI)'),
  ui.Map.Layer(confidence, {min: 0.5, max: 1, palette: ['f2f2f2', '1f1f1f']}, 'Confidence (max probability)', false)
];
if (label) {
  modelLayers.push(ui.Map.Layer(predicted.neq(label).selfMask().updateMask(label.neq(255)),
                                {palette: [WRONG]}, 'Wrong vs label', false));
}
modelLayers.forEach(function (l) { Map.layers().add(l); });
Map.addLayer(ee.Image().byte().paint(footprint, 0, 2), {palette: ['1f1f1f']}, 'Region outline');

var zoomNote = ui.Label('', {color: '6b6b6b', fontSize: '12px'});
var wanted = modelLayers.map(function (l) { return l.getShown(); });
function gateByZoom() {
  var ok = Map.getZoom() >= MIN_ZOOM;
  modelLayers.forEach(function (l, i) { l.setShown(ok && wanted[i]); });
  zoomNote.setValue(ok ? '' : 'Zoom in to ' + MIN_ZOOM + '+ to run the model.');
}
Map.onChangeZoom(gateByZoom);

// ---- legend ----
var legend = ui.Panel({style: {position: 'bottom-left', padding: '8px 12px'}});
legend.add(ui.Label('U-Net ' + VERSION + ' classes', {fontWeight: 'bold'}));
CLASSES.forEach(function (name, i) {
  legend.add(ui.Panel([
    ui.Label('', {backgroundColor: '#' + PALETTE[i], padding: '8px', margin: '2px 6px 2px 0'}),
    ui.Label(name, {margin: '2px 0'})
  ], ui.Panel.Layout.Flow('horizontal')));
});
legend.add(ui.Panel([
  ui.Label('', {backgroundColor: '#' + WRONG, padding: '8px', margin: '2px 6px 2px 0'}),
  ui.Label('wrong vs label', {margin: '2px 0'})
], ui.Panel.Layout.Flow('horizontal')));
legend.add(zoomNote);
Map.add(legend);
gateByZoom();

// ---- export on the region raster's exact pixel grid, for `make parity` ----
var e = EXTENTS[REGION];
var name = 'unet_ee_' + REGION + '_' + VERSION;
Export.image.toDrive({
  image: predicted.unmask(255).toByte(),     // 255 = no data, as in the local prediction maps
  description: name,
  fileNamePrefix: name,
  folder: 'cropmap_ee',
  region: footprint,
  crs: 'EPSG:5070',
  crsTransform: [10, 0, e.x0, 0, -10, e.y0],
  maxPixels: 1e9
});
print('Endpoint', ENDPOINT, 'Region', REGION, 'Export', name + '.tif');
