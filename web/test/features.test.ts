/**
 * Parity of web/src/features.ts with src/features.py (tolerance 1e-5 elementwise).
 * - committed SYNTHETIC fixtures (web/test/fixtures, from scripts/make_parity_fixtures.py);
 * - optional real fixtures (never committed): PARITY_FIXTURES_DIR=C:/data/parity_fixtures npm test
 */
import { describe, expect, it } from "vitest";
import { computeFeatures, featureLayout, linspaceTimes, median } from "../src/features";
import { FIXTURES_DIR, decode, loadFixtures, toSequence, type Fixture } from "./fixtures";

const TOL = 1e-5;

function maxAbsDiff(f: Fixture): { max: number; perCase: number[] } {
  const seq = toSequence(f);
  const perCase = f.cases.map((c) => {
    const want = decode(c.X);
    const got = computeFeatures(seq, c.config);
    expect([got.T, got.D]).toEqual(c.X.shape);
    expect(featureLayout(c.config).names).toEqual(c.feature_names);
    expect(Array.from(got.frameMask)).toEqual(c.frame_mask);
    expect(want.some((v) => v !== 0)).toBe(true); // a real comparison, not zeros vs zeros
    let m = 0;
    for (let i = 0; i < want.length; i++) m = Math.max(m, Math.abs(got.X[i] - want[i]));
    return m;
  });
  return { max: Math.max(...perCase), perCase };
}

describe("features.ts helpers", () => {
  it("median matches numpy for odd and even lengths", () => {
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
  });
  it("linspace matches numpy's formula", () => {
    expect(Array.from(linspaceTimes(5, 3))).toEqual([0, 2, 4]);
    expect(Array.from(linspaceTimes(1, 4))).toEqual([0, 0, 0, 0]);
    const t = linspaceTimes(20, 32);
    expect(t[31]).toBe(19);
    expect(t[1]).toBe(1 * (19 / 31));
  });
});

const synthetic = loadFixtures(FIXTURES_DIR, "synthetic_");

describe("features.ts vs Python on synthetic fixtures", () => {
  it("has the 5 committed synthetic fixtures", () => {
    expect(synthetic.length).toBe(5);
  });
  let overall = 0;
  for (const f of synthetic) {
    it(`${f.name}: ${f.cases.length} configs within ${TOL}`, () => {
      const { max, perCase } = maxAbsDiff(f);
      overall = Math.max(overall, max);
      console.log(`[parity] ${f.name}: max |TS - Python| per config = ${perCase.map((v) => v.toExponential(2)).join(", ")}`);
      expect(max).toBeLessThan(TOL);
    });
  }
  it("reports the overall max diff", () => {
    console.log(`[parity] synthetic overall max |TS - Python| = ${overall.toExponential(3)}`);
  });
});

const realDir = process.env.PARITY_FIXTURES_DIR;
const real = realDir ? loadFixtures(realDir) : [];

describe.skipIf(real.length === 0)("features.ts vs Python on real fixtures (PARITY_FIXTURES_DIR)", () => {
  let overall = 0;
  for (const f of real) {
    it(`${f.name} (${f.n_frames} frames): ${f.cases.length} configs within ${TOL}`, () => {
      const { max, perCase } = maxAbsDiff(f);
      overall = Math.max(overall, max);
      console.log(`[parity] ${f.name}: max |TS - Python| per config = ${perCase.map((v) => v.toExponential(2)).join(", ")}`);
      expect(max).toBeLessThan(TOL);
    });
  }
  it("reports the overall max diff", () => {
    console.log(`[parity] real overall max |TS - Python| = ${overall.toExponential(3)} over ${real.length} sequences`);
  });
});
