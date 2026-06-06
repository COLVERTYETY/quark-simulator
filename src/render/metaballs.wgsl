// Metaball cluster splat (spec §5.2): each particle additively splats a Gaussian
// field into an offscreen rgba16float texture (color premultiplied by field in
// rgb, field weight in alpha). A separate threshold pass turns the summed field
// into blobs so emergent clusters read as single objects.

@group(0) @binding(0) var<uniform> uni : Uniforms;
@group(0) @binding(1) var<storage, read> particles : array<Particle>;
// Classifier output (typeId | stable<<8), so the blobs can honor "label" mode.
@group(0) @binding(2) var<storage, read> labels : array<u32>;

struct SOut {
  @builtin(position) clip : vec4<f32>,
  @location(0) local : vec2<f32>,
  @location(1) tint : vec3<f32>,
};

@vertex
fn vs(
  @builtin(vertex_index) vi : u32,
  @builtin(instance_index) ii : u32,
) -> SOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
  );
  let p = particles[ii];
  let corner = corners[vi];
  // Blob radius a bit larger than the SDF dot so bound neighbors merge, but not
  // so large that the whole soup fuses into one field.
  let r = uni.particleScale * 1.6 * (0.6 + 0.5 * sqrt(max(p.mass, 0.05)));
  let world = p.pos + corner * r;

  var out : SOut;
  out.clip = vec4<f32>(worldToClip(world, uni), 0.0, 1.0);
  out.local = corner;
  // Match the active color scheme (and the legend); label mode reads the
  // per-particle classifier id like the dot renderer does.
  if (uni.colorMode == 6u) {
    out.tint = labelColor(labels[ii]);
  } else {
    out.tint = colorFor(p, uni);
  }
  return out;
}

@fragment
fn fs(in : SOut) -> @location(0) vec4<f32> {
  // Compactly-supported smooth kernel (Wyvill-style): exactly 0 at the quad edge
  // (|local| = 1), so splats leave no hard square boundary. Using exp() here left
  // a residual value at the edge that showed up as rectangular seams.
  let d2 = dot(in.local, in.local);
  let t = max(1.0 - d2, 0.0);
  let g = t * t * t;
  return vec4<f32>(in.tint * g, g);
}
