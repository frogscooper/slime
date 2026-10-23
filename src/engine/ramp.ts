/** Colour ramp stops [t, r, g, b], shared by the CPU renderer and the generated shader code. */
export const RAMP: readonly (readonly [number, number, number, number])[] = [
  [0.0, 0.02, 0.02, 0.035],
  [0.2, 0.1, 0.17, 0.14],
  [0.5, 0.62, 0.5, 0.1],
  [0.8, 0.98, 0.86, 0.32],
  [1.0, 1.0, 0.99, 0.85],
];
export const WALL_RGB = [0.24, 0.26, 0.3] as const;
export const FOOD_RGB = [0.95, 0.3, 0.45] as const;

export function ramp(t0: number): [number, number, number] {
  const t = Math.min(1, Math.max(0, t0));
  for (let i = 1; i < RAMP.length; i++) {
    const [t1, r1, g1, b1] = RAMP[i];
    if (t < t1 || i === RAMP.length - 1) {
      const [t0s, r0, g0, b0] = RAMP[i - 1];
      const k = (t - t0s) / (t1 - t0s);
      return [r0 + (r1 - r0) * k, g0 + (g1 - g0) * k, b0 + (b1 - b0) * k];
    }
  }
  return [1, 1, 1];
}

const f = (n: number) => n.toFixed(4);

export function rampShader(lang: 'wgsl' | 'glsl'): string {
  const v3 = (s: readonly number[]) => (lang === 'wgsl' ? 'vec3<f32>' : 'vec3') + `(${f(s[1])}, ${f(s[2])}, ${f(s[3])})`;
  const lines: string[] = [];
  for (let i = 1; i < RAMP.length; i++) {
    const a = RAMP[i - 1];
    const b = RAMP[i];
    lines.push(`if (t < ${f(b[0])}) { return mix(${v3(a)}, ${v3(b)}, (t - ${f(a[0])}) / ${f(b[0] - a[0])}); }`);
  }
  const last = v3(RAMP[RAMP.length - 1]);
  const consts =
    lang === 'wgsl'
      ? `const WALL_RGB = vec3<f32>(${WALL_RGB.map(f).join(', ')});\nconst FOOD_RGB = vec3<f32>(${FOOD_RGB.map(f).join(', ')});`
      : `const vec3 WALL_RGB = vec3(${WALL_RGB.map(f).join(', ')});\nconst vec3 FOOD_RGB = vec3(${FOOD_RGB.map(f).join(', ')});`;
  const head = lang === 'wgsl' ? 'fn ramp(t0: f32) -> vec3<f32> {\n  let t = clamp(t0, 0.0, 1.0);' : 'vec3 ramp(float t0) {\n  float t = clamp(t0, 0.0, 1.0);';
  return `${consts}\n${head}\n  ${lines.join('\n  ')}\n  return ${last};\n}\n`;
}
