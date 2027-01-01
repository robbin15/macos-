"""Check NativeMetal's A690 AIR frontend and build the isolated arm64e rotation archive."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile

from paths import kernel_src_pins, ROOT, upstream_repo
from toolchain import llvm_tool, zstd_libdir

NM = upstream_repo("NativeMetal-latest")
AIR = NM / "cpp/air-to-nir"
M2V = upstream_repo("metal2vulkan-latest")
SIMD = M2V / "crates/metal2vulkan/src/lower/simd/group.rs"
CHIP = "0x06090000"
BASELINE = ROOT / "evidence/26c62-nm-air.json"
IR3_POLICY = {
    "NM_AIR_W128_MAX_REG": "0",
    "NM_AIR_NO_W8_OCC_RETRY": "1",
    "NM_AIR_CS_SINGLE_LOW_OCC": "0",
    "NM_AIR_CS_SINGLE_ON_SPILL": "0",
}
MESA_IR3_PATCHES = (
    ("patches/mesa-ir3-spill-oom.patch", "src/freedreno/ir3/ir3_spill.c"),
    ("patches/mesa-ir3-sched-blur-spill.patch", "src/freedreno/ir3/ir3_sched.c"),
)


def _mesa_ninja_env(build_path: Path, base_env=None):
    """Provide host macOS SDKROOT for host mesa-tu ninja rebuilds when unset.

    Host mesa-tu invokes raw XcodeDefault.xctoolchain clang without an explicit
    -isysroot flag, so plain shells without SDKROOT fail to find <string.h>.
    Cross builds (e.g. mesa-tu-macos27) embed their own -isysroot and must not
    have host SDKROOT injected.
    """
    if build_path.name != "mesa-tu":
        return None if base_env is None else dict(base_env)
    ninja_file = build_path / "build.ninja"
    if ninja_file.is_file() and "-isysroot" in ninja_file.read_text(encoding="utf-8", errors="ignore"):
        return None if base_env is None else dict(base_env)
    env = dict(os.environ if base_env is None else base_env)
    if sys.platform == "darwin" and not env.get("SDKROOT"):
        sdk = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True
        ).strip()
        if sdk:
            env["SDKROOT"] = sdk
    return env


_LEGACY_IR3_SCHED_V1_SHA256 = {
    "src/freedreno/ir3/ir3.h": "498a94cd7a0a71c9a2aba135b5353af8a483798cb999fc6fd11e831ab4cbf955",
    "src/freedreno/ir3/ir3_compiler_nir.c": "f6c61c1028432e55cce48495cf1417e69ae3e812b8ed1cf71c375c2c2d8eded5",
    "src/freedreno/ir3/ir3_sched.c": "be623e1cd6e57cd1b363a319b829ec1fb55e6bc60ed1905519523ca97caca4a4",
}
_LEGACY_IR3_SCHED_V1_TO_V2_DIFF = 'diff --git a/src/freedreno/ir3/ir3_sched.c b/src/freedreno/ir3/ir3_sched.c\nindex 140766d..e99f801 100644\n--- a/src/freedreno/ir3/ir3_sched.c\n+++ b/src/freedreno/ir3/ir3_sched.c\n@@ -91,9 +91,12 @@ struct ir3_sched_ctx {\n    int remaining_kills;\n    int remaining_tex;\n \n-   /* The registers that the block\'s scheduled instructions keep live, and how\n-    * many may be before saving registers comes before saving syncs.\n+   /* Second-pass register-pressure scheduler state, enabled only when the\n+    * stock schedule exceeds ir3_ra_get_reg_file_limits() and would spill.\n+    * live and live_limit are measured in half-register units matching\n+    * ir3_pressure.full.\n     */\n+   bool reduce_pressure;\n    int live, live_limit;\n \n    bool error;\n@@ -254,14 +257,15 @@ cycle_count(struct ir3_instruction *instr)\n    }\n }\n \n-static int live_effect(struct ir3_instruction *instr);\n+static int live_effect(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr);\n \n static void\n schedule(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)\n {\n    assert(ctx->block == instr->block);\n \n-   ctx->live += live_effect(instr);\n+   if (ctx->reduce_pressure)\n+      ctx->live += live_effect(ctx, instr);\n \n    /* remove from depth list:\n     */\n@@ -344,12 +348,7 @@ schedule(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)\n \n    unsigned cycles = cycle_count(instr);\n \n-   /* A producer that waits for the ones before it is the only one outstanding.\n-    * Meta ops (e.g. shared-reg split/collect) emit no hardware (ss)/(sy) sync.\n-    */\n    if (is_ss_producer(instr)) {\n-      if (!is_meta(instr) && sched_check_src_cond(instr, is_outstanding_ss, ctx))\n-         ctx->first_outstanding_ss_index = ctx->ss_index;\n       ctx->ss_delay = soft_ss_delay(instr);\n       n->ss_index = ctx->ss_index++;\n    } else if (!is_meta(instr) &&\n@@ -366,8 +365,6 @@ schedule(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)\n        * If we can, we\'d like to try to schedule another texture fetch\n        * before scheduling something that would sync.\n        */\n-      if (!is_meta(instr) && sched_check_src_cond(instr, is_outstanding_sy, ctx))\n-         ctx->first_outstanding_sy_index = ctx->sy_index;\n       ctx->sy_delay = soft_sy_delay(instr, ctx->block->shader);\n       assert(ctx->remaining_tex > 0);\n       ctx->remaining_tex--;\n@@ -564,13 +561,9 @@ nearest_use(struct ir3_instruction *instr)\n    return nearest;\n }\n \n-/* The same as nearest_use, but looking for the use that ends the value:\n- * past splits and collects that only pass components on, and past one fetch\n- * that it is a coordinate of, for the texel lives on in its place. By the\n- * next use alone a symmetric blur fetches all texels before accumulating.\n- *\n- * Past one fetch and no more: where each texel is the coordinate of the\n- * next, both components would lead to all that follow.\n+/* Like nearest_use(), but follow splits, collects, and one texture fetch to\n+ * the instruction that consumes the texel so wide blurs consume earlier\n+ * fetches instead of hoisting every fetch ahead of accumulation.\n  */\n static unsigned\n nearest_end(struct ir3_instruction *instr, bool past_fetch)\n@@ -604,14 +597,17 @@ is_only_nonscheduled_use(struct ir3_instruction *instr,\n }\n \n static unsigned\n-new_regs(struct ir3_instruction *instr)\n+new_regs(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)\n {\n    unsigned regs = 0;\n \n    foreach_dst (dst, instr) {\n       if (!is_dest_gpr(dst))\n          continue;\n-      regs += reg_elems(dst);\n+      unsigned elems = reg_elems(dst);\n+      if (ctx->reduce_pressure)\n+         elems *= (dst->flags & IR3_REG_HALF) ? 1u : 2u;\n+      regs += elems;\n    }\n \n    return regs;\n@@ -619,13 +615,13 @@ new_regs(struct ir3_instruction *instr)\n \n /* find net change to live values if instruction were scheduled: */\n static int\n-live_effect(struct ir3_instruction *instr)\n+live_effect(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)\n {\n    struct ir3_sched_node *n = instr->data;\n    int new_live =\n       (n->partially_live || !instr->uses || instr->uses->entries == 0)\n          ? 0\n-         : new_regs(instr);\n+         : new_regs(ctx, instr);\n    int freed_live = 0;\n \n    /* if we schedule something that causes a vecN to be live,\n@@ -642,7 +638,7 @@ live_effect(struct ir3_instruction *instr)\n          continue;\n \n       if (is_only_nonscheduled_use(src, instr))\n-         freed_live += new_regs(src);\n+         freed_live += new_regs(ctx, src);\n    }\n \n    return new_live - freed_live;\n@@ -742,7 +738,7 @@ choose_instr_dec(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes,\n \n       unsigned d = node_delay(ctx, n);\n \n-      int live = live_effect(n->instr);\n+      int live = live_effect(ctx, n->instr);\n       if (live > 0)\n          continue;\n \n@@ -846,10 +842,10 @@ choose_instr_inc(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes,\n       else\n          rank = INC_DISTANCE;\n \n-      /* While there are registers to spare, start early what takes long. */\n-      unsigned distance = ctx->live < ctx->live_limit\n-                             ? (unsigned)nearest_use(n->instr)\n-                             : nearest_end(n->instr, true);\n+      unsigned distance =\n+         (!ctx->reduce_pressure || ctx->live < ctx->live_limit)\n+            ? (unsigned)nearest_use(n->instr)\n+            : nearest_end(n->instr, true);\n \n       if (!chosen || rank > chosen_rank ||\n           (rank == chosen_rank && distance < chosen_distance)) {\n@@ -908,7 +904,7 @@ dump_state(struct ir3_sched_ctx *ctx)\n \n    foreach_sched_node (n, &ctx->dag->heads) {\n       di(n->instr, "maxdel=%3d le=%d del=%u ", n->max_delay,\n-         live_effect(n->instr), node_delay(ctx, n));\n+         live_effect(ctx, n->instr), node_delay(ctx, n));\n \n       util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {\n          struct ir3_sched_node *child = (struct ir3_sched_node *)edge->child;\n@@ -930,11 +926,10 @@ choose_instr(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes)\n    if (chosen)\n       return chosen->instr;\n \n-   /* What is scheduled in place of a deferred instruction can be anything,\n-    * such as the coordinates of every texture fetch to come. Spilling them\n-    * costs far more than the sync.\n+   /* Above live_limit in pressure-reduction mode, draining live values takes\n+    * priority over deferring (ss)/(sy) syncs so ir3_ra() avoids spilling.\n     */\n-   if (ctx->live < ctx->live_limit) {\n+   if (!ctx->reduce_pressure || ctx->live < ctx->live_limit) {\n       chosen = choose_instr_dec(ctx, notes, true);\n       if (chosen)\n          return chosen->instr;\n@@ -1301,14 +1296,14 @@ sched_block(struct ir3_sched_ctx *ctx, struct ir3_block *block)\n       list_addtail(&terminator->node, &block->instr_list);\n }\n \n-int\n-ir3_sched(struct ir3 *ir, struct ir3_shader_variant *v)\n+static int\n+ir3_sched_pass(struct ir3 *ir, bool reduce_pressure, int live_limit)\n {\n    struct ir3_sched_ctx *ctx = rzalloc(NULL, struct ir3_sched_ctx);\n \n    ctx->compiler = ir->compiler;\n-   /* .full counts half registers; live_effect() counts scalar components. */\n-   ctx->live_limit = ir3_ra_get_reg_file_limits(v).full / 2 * 3 / 4;\n+   ctx->reduce_pressure = reduce_pressure;\n+   ctx->live_limit = live_limit;\n \n    foreach_block (block, &ir->block_list) {\n       foreach_instr (instr, &block->instr_list) {\n@@ -1331,6 +1326,40 @@ ir3_sched(struct ir3 *ir, struct ir3_shader_variant *v)\n    return ret;\n }\n \n+static bool\n+ir3_exceeds_reg_limits(struct ir3 *ir, struct ir3_shader_variant *v,\n+                       struct ir3_pressure *limit_out)\n+{\n+   struct ir3_pressure max_pressure;\n+   struct ir3_pressure limit_pressure = ir3_ra_get_reg_file_limits(v);\n+   *limit_out = limit_pressure;\n+\n+   struct ir3_liveness *live = ir3_calc_liveness(NULL, ir);\n+   ir3_calc_pressure(v, live, &max_pressure);\n+   ralloc_free(live);\n+\n+   return max_pressure.full > limit_pressure.full ||\n+          max_pressure.half > limit_pressure.half;\n+}\n+\n+int\n+ir3_sched(struct ir3 *ir, struct ir3_shader_variant *v)\n+{\n+   int ret = ir3_sched_pass(ir, false, 0);\n+   if (ret)\n+      return ret;\n+\n+   struct ir3_pressure limit_pressure;\n+   if (ir3_exceeds_reg_limits(ir, v, &limit_pressure)) {\n+      /* Only re-schedule shaders whose stock schedule would spill in ir3_ra(),\n+       * keeping all non-spilling fragment and compute shaders bit-identical.\n+       */\n+      ret = ir3_sched_pass(ir, true, limit_pressure.full / 2);\n+   }\n+\n+   return ret;\n+}\n+\n static unsigned\n get_array_id(struct ir3_instruction *instr)\n {\n'


def _try_migrate_legacy_ir3_sched_v1(mesa_src: Path, patch_path: Path) -> bool:
    """Upgrade an exact 2a8a830 (v1)-patched mesa-work tree to v2 without touching unknown edits."""
    for rel, expected_sha in _LEGACY_IR3_SCHED_V1_SHA256.items():
        p = mesa_src / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected_sha:
            return False
    chk = subprocess.run(
        ["git", "-C", str(mesa_src), "apply", "--check", "-"],
        input=_LEGACY_IR3_SCHED_V1_TO_V2_DIFF.encode("utf-8"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if chk.returncode != 0:
        return False
    subprocess.run(
        ["git", "-C", str(mesa_src), "apply", "-"],
        input=_LEGACY_IR3_SCHED_V1_TO_V2_DIFF.encode("utf-8"),
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(mesa_src), "apply", "--reverse", "--check", str(patch_path)],
        check=True,
    )
    return True


def ensure_mesa_ir3_patches(mesa_src: Path, mesa_builds=()):
    """Idempotently apply pinned Mesa IR3 patches and rebuild libfreedreno_ir3.a."""
    applied_any = False
    for patch_rel, sentinel_rel in MESA_IR3_PATCHES:
        patch_path = ROOT / patch_rel
        if not patch_path.is_file():
            raise FileNotFoundError(patch_path)
        if not (mesa_src / sentinel_rel).is_file():
            continue
        rev = subprocess.run(
            ["git", "-C", str(mesa_src), "apply", "--reverse", "--check", str(patch_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rev.returncode != 0:
            fwd = subprocess.run(
                ["git", "-C", str(mesa_src), "apply", "--check", str(patch_path)],
                capture_output=True,
                text=True,
            )
            if fwd.returncode != 0:
                if (
                    patch_rel == "patches/mesa-ir3-sched-blur-spill.patch"
                    and _try_migrate_legacy_ir3_sched_v1(mesa_src, patch_path)
                ):
                    applied_any = True
                    continue
                detail = (fwd.stderr or fwd.stdout or "").strip()
                raise RuntimeError(
                    f"Cannot apply {patch_rel} cleanly to {mesa_src} (likely an older patch "
                    f"revision or local edits; refusing to overwrite). Remove {mesa_src} and "
                    f"re-run `make mesa` to regenerate a clean Mesa work tree. Details: {detail}"
                )
            subprocess.run(["git", "-C", str(mesa_src), "apply", str(patch_path)], check=True)
            applied_any = True
    ninja_bin = shutil.which("ninja")
    if not ninja_bin:
        raise FileNotFoundError("ninja missing from PATH")
    for build_dir in mesa_builds:
        build_path = Path(build_dir)
        if (build_path / "build.ninja").is_file():
            subprocess.run(
                [ninja_bin, "-C", str(build_path), "src/freedreno/ir3/libfreedreno_ir3.a"],
                env=_mesa_ninja_env(build_path),
                check=True,
            )
    return applied_any


def a690_compiler_flags():
    """Shared by the synthetic NIR golden and the isolated NativeMetal AIR frontend."""
    mesa = ROOT / ".build/build/mesa-tu"
    src = ROOT / ".build/.cache/mesa-work/src"
    libraries = ("src/freedreno/fdl/libfreedreno_layout.a",
                 "src/freedreno/ir3/libfreedreno_ir3.a",
                 "src/freedreno/isa/libir3encode.a", "src/freedreno/isa/libir3decode.a",
                 "src/freedreno/common/libfreedreno_common.a", "src/compiler/nir/libnir.a",
                 "src/compiler/isaspec/libisaspec.a", "src/compiler/libcompiler.a",
                 "src/util/libmesa_util.a", "src/c11/impl/libmesa_util_c11.a",
                 "src/util/libmesa_util_simd.a", "src/util/blake3/libblake3.a")
    missing = [p for p in (mesa / lib for lib in libraries) if not p.is_file()]
    if not (src / "freedreno/ir3/ir3_shader.h").is_file():
        missing.append(src / "freedreno/ir3/ir3_shader.h")
    try:
        zstd_dir = zstd_libdir()
    except FileNotFoundError:
        zstd_dir = None
        missing.append(Path("libzstd.a (install zstd or set GK3_ZSTD_LIBDIR)"))
    if missing:
        raise SystemExit("A690 IR3 gate needs the pinned local Mesa host build: " +
                         ", ".join(str(p) for p in missing))
    includes = (mesa / "src/freedreno", mesa / "src/freedreno/registers/adreno",
                src / "freedreno", src / "freedreno/fdl",
                mesa / "src/freedreno/common",
                src / "freedreno/common", mesa / "src/compiler/nir",
                mesa / "src/compiler", mesa / "src", src, mesa, src.parent / "include",
                mesa / "include")
    # Same release configuration as Pin `85fda3b36405bcaea8bffc64aa4f2651dc90770d`.
    is_darwin = sys.platform == "darwin"
    defines = ("__STDC_CONSTANT_MACROS", "__STDC_FORMAT_MACROS", "__STDC_LIMIT_MACROS",
               'PACKAGE_VERSION="26.2.0-devel"', "HAVE_PTHREAD=1", "HAVE_STRUCT_TIMESPEC=1",
               "HAVE_FUNC_ATTRIBUTE_PACKED=1", "MESA_DEBUG=0", "UTIL_ARCH_LITTLE_ENDIAN=1",
               "UTIL_ARCH_BIG_ENDIAN=0", "BUILDING_MESA", "HAVE_OPENGL=0",
               "HAVE_OPENGL_ES_1=0", "HAVE_OPENGL_ES_2=0",
               *(("HAVE_MACOS_PLATFORM",) if is_darwin else ()),
               "HAVE_GFX_COMPUTE", "ENABLE_SHADER_CACHE", "HAVE___BUILTIN_BSWAP32",
               "HAVE___BUILTIN_CLZ", "HAVE___BUILTIN_CLZLL", "HAVE___BUILTIN_CTZ",
               "HAVE___BUILTIN_POPCOUNT", "HAVE___BUILTIN_POPCOUNTLL", "HAVE___BUILTIN_FFS",
               "HAVE___BUILTIN_FFSLL", "HAVE_FUNC_ATTRIBUTE_CONST", "HAVE_FUNC_ATTRIBUTE_PURE",
               "HAVE_FUNC_ATTRIBUTE_MALLOC", "HAVE_FUNC_ATTRIBUTE_FORMAT")
    # UniXNU prepends LLVM to PATH inside the kernel build. Always link with
    # the same Xcode ASan runtime on macOS as the standalone host archive.
    cxx = "/usr/bin/clang++" if is_darwin else str(llvm_tool("clang++"))
    cmd = [cxx, "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
           *([] if is_darwin else ["-Wno-missing-designated-field-initializers", "-Wno-missing-field-initializers"]),
           "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    for include in includes:
        cmd.extend(["-isystem", str(include)])
    cmd.extend("-D" + d for d in defines)
    lib_paths = [str(mesa / lib) for lib in libraries]
    if is_darwin:
        link = ["-Wl,-dead_strip", *lib_paths,
                "-L" + str(zstd_dir), "-lz", "-lzstd", "-lpthread", "-lm"]
    else:
        link = ["-Wl,--start-group", *lib_paths, "-Wl,--end-group",
                "-L" + str(zstd_dir), "-lz", "-lzstd", "-lpthread", "-lm"]
    return cmd, link
SYSTEM_LIBS = ("Frameworks/CoreImage", "PrivateFrameworks/RenderBox",
               "Frameworks/QuartzCore", "PrivateFrameworks/SkyLight")


def stage_compiler_policy(cabi, pipeline, *, direct_constants=False):
    # NativeMetal reads the same knobs independently in the cache revision
    # and IR3 retry selection. Host seeds and the plugin must agree on both.
    def replace_once(src, old, new):
        if src.count(old) != 1:
            raise ValueError("NativeMetal compiler policy mismatch: " + old)
        return src.replace(old, new)

    for key, value in IR3_POLICY.items():
        get = f'std::getenv("{key}")'
        pipeline = replace_once(pipeline, get, json.dumps(value))
        if key in ("NM_AIR_W128_MAX_REG", "NM_AIR_NO_W8_OCC_RETRY"):
            cabi = replace_once(cabi, get, json.dumps(value))
        elif key == "NM_AIR_CS_SINGLE_LOW_OCC":
            cabi = replace_once(cabi, f'env_off("{key}")', "true" if value == "0" else "false")
    # The legacy v34 early return bypasses the normal tag builder. Namespace
    # the final revision instead, including the separate c0 upload ABI and
    # Mesa ir3_sched spill-triggered pass revision (s2) so air-v3 caches refresh.
    prefix = "gk3-ir3-a690-cp-s2-" if direct_constants else "gk3-ir3-a690-s2-"
    cabi = replace_once(cabi, "    return sRev.c_str();",
                        f'    static const std::string revision = "{prefix}" + sRev;\n'
                        '    return revision.c_str();')
    return cabi, pipeline


def stage(work, *, direct_constants=False):
    # Only change temporary sources. Do not advertise support to the A7xx
    # packet backend, or let a host-only build read the desktop's cache.
    air_patch = ROOT / "gpu/native/nm-air-weather.patch"
    patched_air = work / "nm_patched"
    air_rel = ("cpp/air-to-nir/src/air_to_nir.cpp",
               "cpp/air-to-nir/src/air_to_nir_cabi.cpp",
               "cpp/air-to-nir/src/ir3_pipeline.cpp")
    for rel in air_rel:
        dst = patched_air / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((NM / rel).read_bytes())
    subprocess.run(["patch", "-p1", "-N", "-i", str(air_patch)], cwd=patched_air, check=True)
    ir3_patched = (patched_air / "cpp/air-to-nir/src/ir3_pipeline.cpp").read_text()
    if "s_allow_preamble_hoist" not in ir3_patched:
        raise ValueError("nm-air-weather.patch did not take effect on ir3_pipeline.cpp")
    text = (patched_air / "cpp/air-to-nir/src/air_to_nir_cabi.cpp").read_text()
    text, ir3_patched = stage_compiler_policy(text, ir3_patched, direct_constants=direct_constants)
    for old, new in (
        ("chip_id != NM_AIR_CHIP_ADRENO_740 && chip_id != NM_AIR_CHIP_ADRENO_750",
         f"chip_id != {CHIP}u"),
        ("fd_dev_gen(&ctx->dev_id) != 7", "fd_dev_gen(&ctx->dev_id) != 6 || info->chip != 6"),
        ("    ctx->dev_info = *info;", """#ifdef GK_VERIFY_FD690
    // Check the raw Mesa profile before NativeMetal makes compiler-local
    // copies (including the deliberate no-SALU compute fallback).
    const auto &p = info->props;
    if (info->num_sp_cores != 8 || info->num_vsc_pipes != 32 ||
        info->cs_shared_mem_size != 32768 || p.instr_cache_size != 127 ||
        p.max_sets != 5 || !p.storage_16bit || !p.has_movs ||
        !p.has_dp2acc || !p.has_dp4acc || !p.has_scalar_alu ||
        !p.has_isam_v || !p.has_ssbo_imm_offsets || !p.mov_half_shared_quirk ||
        !p.prede_nop_quirk || !p.predtf_nop_quirk || !p.broken_ds_ubwc_quirk ||
        p.has_early_preamble) {
        std::free(ctx);
        return NM_AIR_ERR_UNSUPPORTED_CHIP;
    }
#endif
    ctx->dev_info = *info;"""),
    ):
        if text.count(old) != 1:
            raise ValueError("NativeMetal 6e484f5 source mismatch: " + old)
        text = text.replace(old, new)
    if direct_constants:
        # NativeMetal 24d1597 targets a descriptor-backed A7xx path. Our
        # scanout PM4 uploads c0 via CP_LOAD_STATE6 and never binds UBO 3.
        # Mesa 85fda3b3 ir3_compiler.h:26 requires the producer to choose
        # one owner of those registers. An ldc.k would overwrite c0 (#33169).
        push = "opts.push_ubo_with_preamble = true;"
        if text.count(push) != 1:
            raise ValueError("unexpected NativeMetal UBO push option")
        text = text.replace(push, "opts.push_ubo_with_preamble = false;")
    src = work / "air_to_nir_cabi.cpp"
    src.write_text(text)
    (work / "ir3_pipeline.cpp").write_text(ir3_patched)
    # Compile metal2vulkan 0c9db497's measured constant-modulo rule directly.
    # No SPIR-V generation, Vulkan loader or device access is needed.
    group = SIMD.read_text()
    signature = "pub(super) fn constant_fill_width(m: u32) -> u32 {"
    if group.count(signature) != 1:
        raise ValueError("metal2vulkan constant_fill_width source mismatch")
    start = group.index(signature)
    function = group[start:group.index("\n}", start) + 2]
    width = work / "fill_width.rs"
    width.write_text('#![no_std]\n#[unsafe(no_mangle)]\n' +
                     function.replace("pub(super) fn", 'pub extern "C" fn') + "\n")
    obj = width.with_suffix(".o")
    subprocess.run(["rustc", "--edition=2024", "--crate-type=lib", "--emit=obj", "-O",
                    "-C", "panic=abort", width, "-o", obj], check=True)
    text = (patched_air / "cpp/air-to-nir/src/air_to_nir.cpp").read_text()
    anchor = '        if (starts_with(op, "air.simd_shuffle.") && a0() && a1()) {'
    if text.count(anchor) != 1:
        raise ValueError("NativeMetal subgroup lowering source mismatch")
    frontend = work / "air_to_nir.cpp"
    frontend.write_text('extern "C" unsigned constant_fill_width(unsigned);\n' +
                        '#include <cstdlib>\n' +
                        text.replace(anchor, '#include "nativemetal_a690_fill.inc"\n' + anchor))
    worker = work / "nm_air_precompile.cpp"
    text = (AIR / "tools/nm_air_precompile.cpp").read_text()
    success = "            ++pass;\n            if (used_synthetic_fc) {"
    if text.count(success) != 1:
        raise ValueError("NativeMetal precompile accounting source mismatch")
    # Check the actual binary and CP_LOAD_STATE6 immediate range. A successful
    # return code alone cannot prove the compiler used this chip and stage.
    check = """
            const auto &r = sh.reflection;
            if (r.chip_id != chip_id || r.stage != fns[i].stage ||
                !sh.ir3_bytes || r.binary_bytes != sh.ir3_byte_count ||
                !r.instrlen_blocks || !r.sizedwords || r.sizedwords > r.binary_bytes / 4 ||
                (r.imm_word_count && (!r.imm_words || (r.imm_word_count & 3u) ||
                 r.imm_const_offset_vec4 > r.constlen_vec4s ||
                 r.imm_word_count / 4 > r.constlen_vec4s - r.imm_const_offset_vec4))) {
                std::fprintf(stderr, "invalid A690 reflection for entry %u\\n", unsigned(i));
                return 5;
            }
"""
    worker.write_text(text.replace(success, check + success))
    return src, frontend, obj, worker


def build(work, *, direct_constants=False, ensure_mesa_patches=True):
    # Same source list as NativeMetal cpp/air-to-nir/tools/run_air_tests.py.
    if ensure_mesa_patches:
        ensure_mesa_ir3_patches(ROOT / ".build/.cache/mesa-work", (ROOT / ".build/build/mesa-tu",))
    cabi, frontend, width, worker = stage(work, direct_constants=direct_constants)
    flags, link = a690_compiler_flags()
    mesa = ROOT / ".build/build/mesa-tu/src/freedreno"
    src = ROOT / ".build/.cache/mesa-work/src"
    flags += ["-DNM_AIR_HAS_MESA=1", "-DGK_VERIFY_FD690=1", "-DNDEBUG", "-I", AIR / "include", "-I", AIR / "src"]
    # Mesa 85fda3b3 compiler/list.h uses &((t *)p)->field in C++. The NIR
    # first/last helpers pass null for an empty block. Reuse its C offsetof
    # implementation for these plain C structures, retaining UBSan.
    shim = work / "nm_list.h"
    shim.write_text('#include "compiler/list.h"\n#undef exec_list_offsetof\n'
                    '#define exec_list_offsetof(t, f, p) __builtin_offsetof(t, f)\n')
    flags += ["-include", shim, "-iquote", ROOT / "gpu"]
    for folder in (src / "compiler/nir", src / "freedreno/ir3", mesa / "ir3", mesa / "isa"):
        flags.extend(["-isystem", folder])

    def compile_one(path):
        obj = work / (path.stem + ".o")
        subprocess.run([*flags, "-c", path, "-o", obj], check=True)
        return obj

    sources = [AIR / "src" / (s + ".cpp") for s in
               ("mtlb_parser", "bitcode_reader", "air_metadata", "air_cache")]
    sources.extend([work / "ir3_pipeline.cpp", frontend])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        objects = list(pool.map(compile_one, [*sources, cabi, worker]))
    # Use the same archive boundary as NativeMetal's check_arm64e_vm.py.
    # This build is host-architecture, instrumented and never installed.
    archive = work / "libair_to_nir.a"
    if sys.platform == "darwin":
        subprocess.run(["xcrun", "libtool", "-static", "-o", archive, *objects[:-1], width], check=True)
    else:
        archive.unlink(missing_ok=True)
        subprocess.run([str(llvm_tool("llvm-ar")), "rcs", archive, *objects[:-1], width], check=True)
    exe = work / "nm-air"
    subprocess.run([flags[0], "-fsanitize=address,undefined", objects[-1], archive, *link,
                    "-o", exe], check=True)
    return exe


def compiler_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NM_AIR_", "NATIVE_METAL_"))}
    # Keep Mesa's Gen6 decisions. The W128/occupancy retries in NativeMetal
    # ir3_pipeline.cpp:11627 are tuned for A7xx register files.
    env.update(IR3_POLICY)
    return env


def check_rotate(work, *, queue=False, emit_inc=False):
    test_src = ROOT / "tests/nm_air_rotate_host.cpp"
    if test_src.is_file():
        flags, link = a690_compiler_flags()
        exe = work / "rotate-test"
        subprocess.run([*flags, "-UNDEBUG", "-I", AIR / "include", "-I", ROOT / "gpu",
                        "-I", ROOT / ".build/native/rotate", test_src,
                        work / "libair_to_nir.a", *link, "-o", exe], check=True)
        subprocess.run([exe, *([work / "GaokunRotateIR3.inc"] if (queue or emit_inc) else [])],
                       check=True, env=compiler_env())
    if emit_inc and not queue:
        dest = ROOT / ".build/native/rotate/GaokunRotateIR3.inc"
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes((work / "GaokunRotateIR3.inc").read_bytes())
        tmp.replace(dest)
    if queue:
        build_queue(work)


def build_queue(work):
    # Keep the legacy plugin, KMD, and trust cache out of this target.
    client = ROOT / ".build/src/Adreno650"
    gop = ROOT / ".build/src/GopFramebuffer"
    pins = kernel_src_pins()
    for repo, rev in ((client, pins["xVanTuring/Adreno650"]),
                      (gop, pins["UniXNU/GopFramebuffer"]),
                      (NM, "6e484f522ef620d1fa93a58a32f3f27ea054b43e"),
                      (M2V, "0c9db4976504d3eba5898506098e7ec00b7418dc")):
        git = ["git", "-C", repo]
        if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != rev or
                subprocess.check_output(git + ["status", "--porcelain", "-uno"])):
            raise ValueError(f"unexpected revision or edits in {repo.name}")
    common = ["xcrun", "clang++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
              "-I", ROOT / "gpu", "-I", work, "-I", client, "-I", gop]
    frameworks = ["-framework", "Foundation", "-framework", "IOSurface", "-framework", "IOKit"]
    queue_test = ROOT / "tests/nm_rotate_queue.mm"
    if queue_test.is_file():
        test = work / "rotate-queue"
        oracle = work / "scanout-host.o"
        subprocess.run(["xcrun", "clang", "-Wno-override-module", "-O2", "-c",
                        ROOT / ".build/native/rotate/GaokunRotate.ll", "-o", oracle], check=True)
        subprocess.run([*common, "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        queue_test, client / "NativeAdrenoClient.cpp", oracle,
                        *frameworks, "-o", test], check=True)
        subprocess.run([test], check=True)
    product = [*common, "-target", "arm64e-apple-macos27.0", "-O2",
               "-fno-rtti", "-fno-exceptions"]
    objects = []
    for src in (ROOT / "gpu/display/GaokunNativeRotate.cpp", client / "NativeAdrenoClient.cpp"):
        obj = work / (src.stem + ".o")
        subprocess.run([*product, "-c", src, "-o", obj], check=True)
        # libtool -D still records the source mode. Do not depend on umask.
        obj.chmod(0o600)
        objects.append(obj)
    # Link both objects to catch unresolved symbols before publishing an archive.
    subprocess.run([*product, "-dynamiclib", *objects, *frameworks,
                    "-o", work / "link-test.dylib"], check=True)
    dest = ROOT / ".build/native/rotate"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        lib = Path(tmp) / "libGaokunNativeRotate.a"
        subprocess.run(["xcrun", "libtool", "-static", "-D", "-o", lib, *objects], check=True)
        subprocess.run(["xcrun", "lipo", lib, "-verify_arch", "arm64e"], check=True)
        target = dest / lib.name
        generated = "GaokunRotateIR3.inc"
        (lib.parent / generated).write_bytes((work / generated).read_bytes())
        (lib.parent / generated).replace(dest / generated)
        lib.replace(target)
    print(target, hashlib.sha256(target.read_bytes()).hexdigest())


def probe(compiler, libraries):
    # Reject unsupported chips at compiler creation, before parsing AIR.
    env = compiler_env()
    for chip in ("a740", "a750", "0x06050000"):
        bad = subprocess.run([compiler, libraries[0], "--chip", chip], env=env,
                             capture_output=True, text=True)
        if bad.returncode != 4 or "nm_air_compiler_create(" not in bad.stderr:
            raise ValueError(f"unexpected {chip} admission result: {bad.stderr}")
    reports = {}
    for lib in libraries:
        result = json.loads(subprocess.check_output([compiler, lib, "--chip", CHIP], env=env))
        if (not result.get("entries") or result["entries"] != result["pass"] + result["fail"]
                or result["pass"] != result["pass_fc0"] + result["pass_synthetic_fc"]
                or not result["ir3_bytes"] or result["cache_hits"] or result["cache_stores"]):
            raise ValueError(f"invalid or empty offline compile for {lib.name}: {result}")
        with lib.open("rb") as blob:
            key = hashlib.file_digest(blob, "sha256").hexdigest()
        reports[key] = dict(library=next((p.stem for p in lib.parents if p.suffix == ".framework"),
                                         lib.name), **result)
    return reports


def check_26c62(reports):
    if not BASELINE.is_file():
        return
    expected = json.loads(BASELINE.read_text())
    if reports.keys() != expected.keys():
        raise ValueError("input metallib digests differ from 26C62 baseline")
    for key, row in reports.items():
        old = expected[key]
        if (any(row[k] != old[k] for k in ("entries", "skipped_vis", "skipped_nobc"))
                or any(row[k] < old[k] for k in ("pass", "pass_fc0"))
                or any(n > old["errs"].get(err, 0) for err, n in row["errs"].items())):
            raise ValueError(f"A690 offline regression: {row['library']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libraries", nargs="*", type=Path)
    parser.add_argument("--rotate", action="store_true",
                        help="verify GaokunRotate AIR -> IR3 -> PM4 after make local-rotate")
    parser.add_argument("--check-26c62", type=Path, metavar="ROOT",
                        help="check four system libraries against the offline 26C62 baseline")
    parser.add_argument("--queue", action="store_true", help="also validate and build the arm64e rotation queue")
    parser.add_argument("--emit-inc", action="store_true", help="write .build/native/rotate/GaokunRotateIR3.inc without Darwin queue link")
    args = parser.parse_args()
    if (args.queue or args.emit_inc) and not args.rotate:
        parser.error("--queue/--emit-inc requires --rotate")
    if args.libraries and args.check_26c62:
        parser.error("choose explicit metallibs or --check-26c62 ROOT")
    if not (args.libraries or args.check_26c62 or args.rotate):
        parser.error("supply metallibs, --check-26c62 ROOT or --rotate")
    if args.rotate and not (ROOT / ".build/native/rotate/GaokunRotateAir.inc").is_file():
        parser.error("missing GaokunRotate AIR, run make local-rotate first")
    if args.check_26c62:
        system = args.check_26c62 / "System/Library"
        version = plistlib.loads((system / "CoreServices/SystemVersion.plist").read_bytes())
        if version["ProductBuildVersion"] != "26C62":
            parser.error("expected a 26C62 system image")
        for name in SYSTEM_LIBS:
            filename = "SkyLightShaders.air64.metallib" if name.endswith("SkyLight") else "default.metallib"
            args.libraries.append(system / f"{name}.framework/Versions/A/Resources" / filename)
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as tmp:
        if args.rotate:
            rotate = Path(tmp) / "scanout"
            rotate.mkdir()
            build(rotate, direct_constants=True)
            check_rotate(rotate, queue=args.queue, emit_inc=args.emit_inc)
        if args.libraries:
            compiler = build(Path(tmp))
            reports = probe(compiler, args.libraries)
            print(json.dumps(reports, indent=2, sort_keys=True))
            if args.check_26c62:
                check_26c62(reports)
