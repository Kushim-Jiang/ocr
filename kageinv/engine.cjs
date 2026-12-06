// Shared forward oracle configuration.
//
// kage-editor does not use the engine's raw defaults: `getKage(..., shotai)`
// resets the Mincho pen to the editor's calibrated values (src/kage.ts).  Every
// experiment must use the same parameters, otherwise the corpus statistics and
// the recovered expressions describe a different renderer.
const { Kage } = require("D:/Github/kage-editor/node_modules/@kurgm/kage-engine");

function makeKage() {
  const kage = new Kage();
  Object.assign(kage.kFont, {
    kMinWidthT: 3.6,
    kMinWidthY: 1.2,
    kWidth: 3,
    kKakato: 1.8,
    kL2RDfatten: 1.1,
    kMage: 6,
  });
  return kage;
}

module.exports = { makeKage };
