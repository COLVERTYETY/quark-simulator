// Field overlays (spec §6): rendered at low resolution into an offscreen texture,
// then composited under the particles. A fullscreen triangle maps each pixel to a
// world position and sums per-particle contributions. Enabled overlays stack.

@group(0) @binding(0) var<uniform> uni : Uniforms;
@group(0) @binding(1) var<storage, read> particles : array<Particle>;

struct VOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) clip : vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vi : u32) -> VOut {
  var tri = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  var out : VOut;
  out.pos = vec4<f32>(tri[vi], 0.0, 1.0);
  out.clip = tri[vi];
  return out;
}

fn clipToWorld(c : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    c.x * uni.aspect / uni.camZoom + uni.camPan.x,
    c.y / uni.camZoom + uni.camPan.y,
  );
}

// Overlay flag bits (must match OVERLAY_FLAGS in constants.ts).
const FLAG_COLOR_FIELD : u32 = 2u;
const FLAG_CHARGE_FIELD : u32 = 4u;
const FLAG_VELOCITY : u32 = 8u;

@fragment
fn fs(in : VOut) -> @location(0) vec4<f32> {
  let world = clipToWorld(in.clip);

  var colorSum = vec2<f32>(0.0, 0.0);
  var chargePot = 0.0;
  var keDensity = 0.0;

  for (var j : u32 = 0u; j < uni.N; j = j + 1u) {
    let p = particles[j];
    let d = p.pos - world;
    let r2 = dot(d, d) + 1.0;
    let r = sqrt(r2);
    let wColor = exp(-r / uni.rColor);
    colorSum += p.color * wColor;
    chargePot += p.charge / r2;
    let ke = 0.5 * p.mass * dot(p.vel, p.vel);
    keDensity += ke * exp(-r / (uni.rColor * 0.5));
  }

  var acc = vec3<f32>(0.0, 0.0, 0.0);
  var count = 0.0;

  if ((uni.flags & FLAG_COLOR_FIELD) != 0u) {
    let mag = clamp(length(colorSum) * 0.5, 0.0, 1.0);
    let h = (atan2(colorSum.y, colorSum.x) / (2.0 * PI)) + 0.5;
    acc += hsv2rgb(h, 0.9, mag);
    count += 1.0;
  }
  if ((uni.flags & FLAG_CHARGE_FIELD) != 0u) {
    let t = clamp(chargePot * 0.5 + 0.5, 0.0, 1.0);
    // blue (negative) -> grey -> red (positive)
    acc += mix(vec3<f32>(0.2, 0.4, 0.95), vec3<f32>(0.95, 0.3, 0.3), t);
    count += 1.0;
  }
  if ((uni.flags & FLAG_VELOCITY) != 0u) {
    let t = clamp(keDensity / 40.0, 0.0, 1.0);
    acc += hsv2rgb((1.0 - t) * 0.66, 0.85, 0.3 + 0.7 * t);
    count += 1.0;
  }

  if (count < 0.5) { discard; }
  return vec4<f32>(acc / count, 0.6);
}
