// Export a checkable bound without loading the simulator or the UI.
const fs = require("node:fs"),
  F = require("../web/kernel.js");
require("../web/reach.js");

if (![4, 5].includes(process.argv.length)) {
  console.error(
    "Usage: node scripts/reach.cjs WORLD.json OUTPUT.json [radius-mm]",
  );
  process.exitCode = 2;
} else {
  const doc = F.validate(JSON.parse(fs.readFileSync(process.argv[2])));
  const r =
    process.argv.length === 5
      ? Number(process.argv[4]) / 1000
      : doc.shape_search?.virtual_radius_m;
  const proof = F.shapeCertificate(doc, r);
  fs.writeFileSync(process.argv[3], JSON.stringify(proof), {
    flag: "wx",
    mode: 0o600,
  });
  console.log(
    "Static relaxation (mm)",
    proof.minimum_error_um / 1000,
    proof.witness_error_um / 1000,
  );
}
