/** Parity of web/src/hands.ts with mp_extract.dedupe_hands / assign_hands (random cases from Python). */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { assignHands, dedupeHands, frameFromResults, type Convention, type XY } from "../src/hands";
import { FIXTURES_DIR } from "./fixtures";

interface Case {
  hands: XY[][];
  labels: string[];
  scores: number[];
  pose_wrists: [XY, XY] | null;
  image_wh: [number, number];
  convention: Convention;
  expected: { keep: number[]; mapping: Record<string, number>; method: string };
}

const data = JSON.parse(readFileSync(join(FIXTURES_DIR, "hand_assignment.json"), "utf-8")) as { cases: Case[] };

describe("hand assignment vs Python", () => {
  it(`matches all ${data.cases.length} cases`, () => {
    let dup = 0;
    for (const c of data.cases) {
      const keep = c.hands.length ? dedupeHands(c.hands, c.scores, c.image_wh) : [];
      expect(keep).toEqual(c.expected.keep);
      if (keep.length < c.hands.length) dup++;
      const res = assignHands(
        keep.map((k) => c.hands[k][0]),
        keep.map((k) => c.labels[k]),
        keep.map((k) => c.scores[k]),
        c.pose_wrists,
        c.image_wh,
        c.convention,
      );
      expect(res.method).toBe(c.expected.method);
      expect(res.mapping).toEqual(c.expected.mapping);
    }
    expect(dup).toBeGreaterThan(0); // the fixture exercises duplicate removal
  });
});

describe("frameFromResults", () => {
  const hand = (wx: number, wy: number) =>
    Array.from({ length: 21 }, (_, i) => ({ x: wx + 0.01 * Math.cos(i), y: wy - 0.01 * i, z: 0 }));
  const pose = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.3, z: 0, visibility: 0.9 }));
  pose[15] = { x: 0.65, y: 0.6, z: 0, visibility: 0.9 }; // signer's left wrist (image right)
  pose[16] = { x: 0.35, y: 0.6, z: 0, visibility: 0.9 }; // signer's right wrist (image left)

  it("assigns by pose wrists, ignoring labels", () => {
    const fr = frameFromResults(pose, [
      { landmarks: hand(0.36, 0.6), label: "Left", score: 0.9 },
      { landmarks: hand(0.66, 0.6), label: "Left", score: 0.8 },
    ], [640, 480]);
    expect(fr.assign).toBe("pose");
    expect(fr.leftOk && fr.rightOk).toBe(true);
    expect(fr.right[0]).toBeCloseTo(0.36 + 0.01, 6);
    expect(fr.left[0]).toBeCloseTo(0.66 + 0.01, 6);
  });

  it("falls back to the handedness label without a pose", () => {
    const fr = frameFromResults(null, [{ landmarks: hand(0.4, 0.5), label: "Left", score: 0.9 }], [640, 480]);
    expect(fr.assign).toBe("handedness");
    expect(fr.leftOk).toBe(true);
    expect(fr.rightOk).toBe(false);
  });

  it("drops a duplicate detection of the same hand", () => {
    const fr = frameFromResults(pose, [
      { landmarks: hand(0.36, 0.6), label: "Right", score: 0.7 },
      { landmarks: hand(0.361, 0.6), label: "Right", score: 0.9 },
    ], [640, 480]);
    expect(fr.nHands).toBe(1);
    expect(fr.rightOk).toBe(true);
    expect(fr.leftOk).toBe(false);
  });
});
