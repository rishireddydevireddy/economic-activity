// Google Earth Engine script: Extract annual VIIRS luminosity indicators for CONUS US counties.
// Paste into https://code.earthengine.google.com/ and run, then export from the Tasks tab.

var YEARS = [2019, 2020, 2021];

// Keep CONUS states + DC (FIPS <= '56', excluding AK='02' and HI='15')
var conusFilter = ee.Filter.and(
  ee.Filter.lte('STATEFP', '56'),
  ee.Filter.neq('STATEFP', '02'),
  ee.Filter.neq('STATEFP', '15')
);

var counties = ee.FeatureCollection('TIGER/2018/Counties').filter(conusFilter);

var viirsCol = ee.ImageCollection('NOAA/VIIRS/DNB/ANNUAL_V21');

var combinedReducer = ee.Reducer.sum()
  .combine({reducer2: ee.Reducer.mean(), sharedInputs: true})
  .combine({reducer2: ee.Reducer.stdDev(), sharedInputs: true})
  .combine({reducer2: ee.Reducer.max(), sharedInputs: true})
  .combine({reducer2: ee.Reducer.percentile([90]), sharedInputs: true});

var extractYear = function(year, targetCounties) {
  var collection = targetCounties || counties;
  var img = ee.Image(
    viirsCol.filter(ee.Filter.calendarRange(year, year, 'year')).first()
  )
    .select('average_masked')
    .unmask(0)
    .max(0);

  var stack = ee.Image.cat([
    img.rename('rad'),
    img.gt(1).rename('gt1'),
    img.gt(5).rename('gt5'),
    img.gt(10).rename('gt10')
  ]);

  var stats = stack.reduceRegions({
    collection: collection,
    reducer: combinedReducer,
    scale: 463.83,
    tileScale: 4
  });

  return stats.map(function(f) {
    var sumRad = ee.Number(ee.Algorithms.If(f.get('rad_sum'), f.get('rad_sum'), 0));
    var areaKm2 = f.geometry().area(100).divide(1e6);
    return f.set({
      'fips': f.get('GEOID'),
      'year': year,
      'sum_radiance': sumRad,
      'mean_radiance': f.get('rad_mean'),
      'std_radiance': f.get('rad_stdDev'),
      'max_radiance': f.get('rad_max'),
      'p90_radiance': f.get('rad_p90'),
      'lit_frac_gt1': f.get('gt1_mean'),
      'lit_frac_gt5': f.get('gt5_mean'),
      'lit_frac_gt10': f.get('gt10_mean'),
      'area_km2': areaKm2,
      'radiance_density': sumRad.divide(areaKm2)
    });
  });
};

// Quick console & map feedback (does not slow down the export)
print('CONUS counties:', counties.size());
print('Sample extracted row (1 county, 2021):', extractYear(2021, counties.limit(1)).first());
print('Next step: Open the Tasks tab (top-right) and click Run on "us_county_viirs_features".');

var previewImg = ee.Image(
  viirsCol.filter(ee.Filter.calendarRange(2021, 2021, 'year')).first()
).select('average_masked');
Map.setCenter(-98.5, 39.8, 4);
Map.addLayer(previewImg.max(0.1).log10(), {min: -1, max: 2, palette: ['0b1021', '1d4ed8', 'facc15', 'ffffff']}, 'VIIRS 2021 (log10)');

var allYears = ee.FeatureCollection(YEARS.map(function(y) {
  return extractYear(y, counties);
})).flatten();

Export.table.toDrive({
  collection: allYears,
  description: 'us_county_viirs_features',
  fileNamePrefix: 'us_county_viirs_features',
  fileFormat: 'CSV',
  selectors: [
    'fips', 'year', 'NAME',
    'sum_radiance', 'mean_radiance', 'std_radiance', 'max_radiance', 'p90_radiance',
    'lit_frac_gt1', 'lit_frac_gt5', 'lit_frac_gt10',
    'area_km2', 'radiance_density'
  ]
});
