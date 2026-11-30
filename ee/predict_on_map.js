/**
 * Corn / soybean / other map from the crop_mapping_gcp U-Net, for the Code Editor or as an EE App.
 *
 * One script, two modes:
 *   static (default)  precomputed U-Net maps stored as assets (`make maps`): always works, never
 *                     calls Vertex AI, costs nothing to keep online.
 *   live              runs the model on the Vertex AI endpoint (ee.Model.fromVertexAi); needs a
 *                     deployed model (`make deploy`). In the app, add  #mode=live  to the URL.
 * Region: the drop-down, or  #region=<name>  in the URL; Earth Engine separates parameters with ;
 *   e.g.  #mode=live;region=ne_mead;
 *
 * Code Editor: select project project-8782434a-5e8c-41a0-b18 and Run.
 * Parity export (live mode only): set DEFAULT_MODE = 'live' and EXPORT_TASK = true, Run, start the
 * task in the Tasks tab, save the GeoTIFF into data/ee/, then `make parity EE=data/ee/<file>.tif`.
 * Keep EXPORT_TASK = false when publishing: apps cannot start export tasks.
 */

var PROJECT = 'project-8782434a-5e8c-41a0-b18';
var ENDPOINT = 'projects/project-8782434a-5e8c-41a0-b18/locations/us-central1/endpoints/5229695665877024768';
var STATIC_ALIAS = 'v0-2-0';     // version of the precomputed maps (assets pred_unet_<alias>_<region>)
var LIVE_ALIAS = 'v0-2-0';       // version deployed on the endpoint (`make serving-status`; names only)
var DEFAULT_MODE = 'static';     // 'static' | 'live'
var DEFAULT_REGION = 'in_lafayette';
var EXPORT_TASK = false;         // true only in the Code Editor, for `make parity`
var LIVE_MIN_ZOOM = 14;          // live inference runs on 10 m pixels: keep the view small

var MODE = ui.url.get('mode', DEFAULT_MODE) === 'live' ? 'live' : 'static';

// The 21 model inputs, in training order: <feature>_<period>, export scale (x1e4).
var FEATURES = ['b2', 'b3', 'b4', 'b8', 'b11', 'b12', 'ndvi'];
var PERIODS = ['p1', 'p2', 'p3'];
var BANDS = [];
PERIODS.forEach(function (p) { FEATURES.forEach(function (f) { BANDS.push(f + '_' + p); }); });

var CLASSES = ['other', 'corn', 'soybean'];
var PALETTE = ['257de0', 'f47230', '00b894'];   // same class colours as reports/figures
var WRONG = 'dc3c3d';

var REGIONS = ['ia_ames', 'il_champaign', 'mn_mankato', 'ne_mead', 'in_lafayette'];
var REGION_LABELS = {
  ia_ames: 'Ames, Iowa (training)',
  il_champaign: 'Champaign, Illinois (training)',
  mn_mankato: 'Mankato, Minnesota (training)',
  ne_mead: 'Mead, Nebraska (validation)',
  in_lafayette: 'Lafayette, Indiana (test, never seen in training)'
};
var startRegion = ui.url.get('region', DEFAULT_REGION);
if (REGIONS.indexOf(startRegion) < 0) { startRegion = DEFAULT_REGION; }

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

var model = null;
if (MODE === 'live') {
  model = ee.Model.fromVertexAi({
    endpoint: ENDPOINT,
    inputTileSize: [64, 64],
    inputOverlapSize: [16, 16],    // per edge: 96x96 px per request, ~1.03 MB < 1.5 MB maxPayloadBytes
    proj: GRID,
    fixInputProj: true,
    outputBands: {probs: {type: ee.PixelType.float(), dimensions: 1}}
  });
}

// Inputs, label and U-Net output for one region, in the current mode.
function regionImages(region) {
  var src = ee.Image('projects/' + PROJECT + '/assets/cropmap/cornbelt_' + region + '_2024');
  var features = src.select(BANDS).toFloat();
  var hasData = features.reduce(ee.Reducer.anyNonZero());   // no-data corners: every band is 0
  var out = {features: features, hasData: hasData, label: src.select('label')};
  if (MODE === 'live') {
    var probs = model.predictImage(features);                // per pixel: [other, corn, soybean]
    out.predicted = probs.arrayArgmax().arrayGet([0]).toByte().rename('class').updateMask(hasData);
    out.confidence = probs.arrayReduce(ee.Reducer.max(), [0]).arrayGet([0]).updateMask(hasData);
    out.name = 'U-Net ' + LIVE_ALIAS + ' (live, Vertex AI)';
  } else {
    var pred = ee.Image('projects/' + PROJECT + '/assets/cropmap/pred_unet_' + STATIC_ALIAS + '_' + region);
    out.predicted = pred.select('class');
    out.confidence = pred.select('confidence').divide(100);
    out.name = 'U-Net ' + STATIC_ALIAS + ' (precomputed)';
  }
  return out;
}

// ---- map layers ----
var modelLayers = [];
var wanted = [];
var zoomNote = ui.Label('', {color: '6b6b6b', fontSize: '12px'});

function gateByZoom() {
  var ok = MODE !== 'live' || Map.getZoom() >= LIVE_MIN_ZOOM;
  modelLayers.forEach(function (l, i) { l.setShown(ok && wanted[i]); });
  zoomNote.setValue(ok ? '' : 'Zoom in to ' + LIVE_MIN_ZOOM + '+ to run the live model.');
}

function show(region) {
  ui.url.set('region', region);
  var im = regionImages(region);
  var footprint = regionRect(region);
  var label = im.label.updateMask(im.label.neq(255)).updateMask(im.hasData);   // ignore + no-data corners
  Map.layers().reset();
  Map.addLayer(im.features.select(['b4_p2', 'b3_p2', 'b2_p2']).updateMask(im.hasData),
               {min: 0, max: 2500}, 'Sentinel-2 true colour (p2)');
  Map.addLayer(label, {min: 0, max: 2, palette: PALETTE}, 'Label (CDL-derived)', false);
  modelLayers = [
    ui.Map.Layer(im.predicted, {min: 0, max: 2, palette: PALETTE}, im.name),
    ui.Map.Layer(im.confidence, {min: 0.5, max: 1, palette: ['f2f2f2', '1f1f1f']}, 'Confidence (max probability)'),
    ui.Map.Layer(im.predicted.neq(label).selfMask(), {palette: [WRONG]}, 'Wrong vs label')
  ];
  wanted = [true, false, false];
  modelLayers.forEach(function (l, i) { l.setShown(wanted[i]); Map.layers().add(l); });
  Map.addLayer(ee.Image().byte().paint(footprint, 0, 2), {palette: ['1f1f1f']}, 'Region outline');
  Map.centerObject(footprint, MODE === 'live' ? LIVE_MIN_ZOOM : 13);
  gateByZoom();
}

// ---- side panel ----
function swatch(colour, text) {
  return ui.Panel([
    ui.Label('', {backgroundColor: '#' + colour, padding: '8px', margin: '2px 6px 2px 0'}),
    ui.Label(text, {margin: '2px 0'})
  ], ui.Panel.Layout.Flow('horizontal'));
}

var panel = ui.Panel({style: {width: '320px', padding: '8px'}});
panel.add(ui.Label('Corn and soybean map, 2024', {fontSize: '18px', fontWeight: 'bold'}));
panel.add(ui.Label('U-Net on three-period Sentinel-2 composites (21 bands, 10 m). Trained on Iowa, ' +
                   'Illinois and Minnesota; versions chosen on Nebraska; Indiana is never seen in training.',
                   {fontSize: '12px'}));
panel.add(ui.Label(MODE === 'live'
    ? 'Live mode: every tile is predicted by the model on the Vertex AI endpoint.'
    : 'Showing precomputed U-Net ' + STATIC_ALIAS + ' maps. Live inference: add #mode=live to the ' +
      'URL while the model is deployed.', {fontSize: '12px', color: '6b6b6b'}));
panel.add(ui.Label('Region', {fontWeight: 'bold'}));
panel.add(ui.Select({
  items: REGIONS.map(function (r) { return {label: REGION_LABELS[r], value: r}; }),
  value: startRegion,
  onChange: show
}));
panel.add(ui.Label('Classes', {fontWeight: 'bold'}));
CLASSES.forEach(function (name, i) { panel.add(swatch(PALETTE[i], name)); });
panel.add(swatch(WRONG, 'wrong vs label (layer off by default)'));
panel.add(zoomNote);
ui.root.insert(0, panel);

Map.setOptions('HYBRID');
Map.onChangeZoom(gateByZoom);
show(startRegion);

// ---- parity export on the region raster's exact pixel grid (Code Editor, live mode) ----
if (EXPORT_TASK && MODE === 'live') {
  var e = EXTENTS[startRegion];
  var exportName = 'unet_ee_' + startRegion + '_' + LIVE_ALIAS;
  Export.image.toDrive({
    image: regionImages(startRegion).predicted.unmask(255).toByte(),   // 255 = no data
    description: exportName,
    fileNamePrefix: exportName,
    folder: 'cropmap_ee',
    region: regionRect(startRegion),
    crs: 'EPSG:5070',
    crsTransform: [10, 0, e.x0, 0, -10, e.y0],
    maxPixels: 1e9
  });
}
