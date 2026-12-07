import bmesh, json, sys
def dump(bm):
    bm.verts.ensure_lookup_table()
    return {"v": [[round(c, 9) for c in v.co] for v in bm.verts], "f": [[v.index for v in f.verts] for f in bm.faces]}
out = {}
bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0); out["uvsphere"] = dump(bm)
bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=0.5); out["uvsphere_half"] = dump(bm)
for segs in (12, 16):
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=1.0, radius2=1.0, depth=1.0); out[f"cyl{segs}"] = dump(bm)
bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=1.0, radius2=0.0, depth=1.0); out["cone12"] = dump(bm)
bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); out["cube"] = dump(bm)
bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0); out["ico1"] = dump(bm)
bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5); out["grid"] = dump(bm)
vs_ = ((-.5, -.5, -.5), (.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, -.5), (.5, .5, -.5), (-.5, .5, .5))
bm = bmesh.new(); vs = [bm.verts.new(c) for c in vs_]
for f in ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (0, 3, 5, 2), (1, 2, 5, 4)):
    bm.faces.new([vs[i] for i in f])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces); out["wedge"] = dump(bm)
json.dump(out, open(sys.argv[-1], "w"))
print({k: (len(v["v"]), len(v["f"])) for k, v in out.items()})
