//VERSION=3
// Paste into Copernicus Browser: Sentinel-2 L1C > Custom.
// Uses the same brightness range as the EuroSAT training images (0 to 0.275).
function setup() {
  return { input: ["B02", "B03", "B04", "dataMask"], output: { bands: 4 } };
}
function evaluatePixel(s) {
  return [s.B04 / 0.275, s.B03 / 0.275, s.B02 / 0.275, s.dataMask];
}
