const std = @import("std");
const ggufy = @import("ggufy");
const st = ggufy.safetensor;
const types = ggufy.types;
const gguf = ggufy.gguf;
const clap = @import("clap");
const imagearch = ggufy.imageArch;
const conv = ggufy.convert;
const Target = ggufy.target;

const build_options = @import("build_options");

const Command = enum {
    header,
    tree,
    metadata,
    convert,
    template,
    names,
    sensitivities,
    version,
};

// ---------------------------------------------------------------------------
// Logging: per-tensor and planning chatter is logged at debug level and shown
// only with --verbose. A plain run shows a progress bar instead of one line per
// tensor (a large model used to print thousands of lines).
// ---------------------------------------------------------------------------

var verbose: bool = false;

pub const std_options: std.Options = .{
    // Compile every level in; `cliLog` filters at run time on --verbose.
    .log_level = .debug,
    .logFn = cliLog,
};

fn cliLog(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    if (level == .debug and !verbose) return;
    std.log.defaultLog(level, scope, format, args);
}

// ---------------------------------------------------------------------------
// Conversion progress
// ---------------------------------------------------------------------------

const CliProgress = struct {
    node: std.Progress.Node,
    /// stderr is a terminal: std.Progress draws a live bar there. Otherwise
    /// (a pipe, a log file, Docker without -t) a line every 10% says it is alive.
    tty: bool,
    last_done: u32 = 0,
    last_tenth: u32 = 0,
};

fn onProgress(
    ctx: ?*anyopaque,
    done: u32,
    total: u32,
    name: []const u8,
    src_type: []const u8,
    dst_type: []const u8,
    n_elements: u64,
) void {
    _ = name;
    _ = src_type;
    _ = dst_type;
    _ = n_elements;
    const p: *CliProgress = @ptrCast(@alignCast(ctx.?));
    // A second output (the mmproj of a vision model) counts from 1 again.
    if (done < p.last_done) p.last_tenth = 0;
    p.last_done = done;
    p.node.setEstimatedTotalItems(total);
    p.node.setCompletedItems(done);
    if (p.tty or verbose or total == 0) return;
    const tenth = done * 10 / total;
    if (tenth > p.last_tenth) {
        p.last_tenth = tenth;
        std.log.info("{d}% written ({d}/{d} tensors)", .{ tenth * 10, done, total });
    }
}

/// Convert with a progress bar, explaining the refusals convert() leaves to us.
fn runConvert(
    f: anytype,
    opts: conv.ConvertOptions,
    io: std.Io,
    allocator: std.mem.Allocator,
    arena_alloc: std.mem.Allocator,
) !void {
    const tty = std.Io.File.stderr().isTty(io) catch false;
    var prog = CliProgress{
        .node = std.Progress.start(io, .{
            .root_name = "Writing tensors",
            .disable_printing = verbose or !tty,
        }),
        .tty = tty,
    };
    defer prog.node.end();
    var with_progress = opts;
    with_progress.callbacks = .{ .progress_fn = onProgress, .progress_ctx = &prog };
    conv.convert(f, with_progress, allocator, arena_alloc) catch |err| {
        if (err == error.UnknownArchitecture) {
            std.log.err("Architecture not recognized. Pass --allow-unknown-arch (-u) to convert anyway. Results may be suboptimal.", .{});
        }
        exitIfExplained(err);
        return err;
    };
}

// ---------------------------------------------------------------------------
// Argument parsing: named choices with a "did you mean" instead of clap's bare
// NameNotPartOfEnum.
// ---------------------------------------------------------------------------

const command_names = [_][]const u8{ "header", "tree", "metadata", "convert", "template", "names", "sensitivities", "version" };
const gguf_types = [_][]const u8{ "f32", "f16", "bf16", "q8_0", "q6_k", "q5_k", "q5_1", "q5_0", "q4_k", "q4_1", "q4_0", "q3_k", "q2_k", "iq4_xs", "iq4_nl", "iq3_s", "iq3_xxs", "iq2_s", "iq2_xs", "iq2_xxs", "iq1_m", "iq1_s" };
const safetensors_types = [_][]const u8{ "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2", "SCALED_F8_E4M3", "F4_E2M1", "MXFP4", "MXFP8_E4M3", "NVFP4", "INT8", "INT8_CONVROT", "INT4_CONVROT", "INT4_CONVROT_SR", "ASYM_W4A8_INT8", "ASYM_W4A8_INT8_ZP", "W6A8_INT8" };
const datatype_names = gguf_types ++ safetensors_types;
const filetype_names = [_][]const u8{ "gguf", "safetensors" };
const target_names = [_][]const u8{ "comfyui", "sdcpp", "llamacpp", "transformers", "tensorpencil", "custom" };
const attention_names = [_][]const u8{ "keep", "int8", "default" };

fn joinComptime(comptime items: []const []const u8, comptime sep: []const u8) []const u8 {
    comptime {
        var s: []const u8 = "";
        for (items, 0..) |item, i| s = s ++ (if (i == 0) "" else sep) ++ item;
        return s;
    }
}

/// Case-insensitive Levenshtein distance; long inputs count as far away.
fn editDistance(a: []const u8, b: []const u8) usize {
    const max = 63;
    if (a.len > max or b.len > max) return std.math.maxInt(usize);
    var prev: [max + 1]usize = undefined;
    var cur: [max + 1]usize = undefined;
    for (0..b.len + 1) |j| prev[j] = j;
    for (a, 0..) |ca, i| {
        cur[0] = i + 1;
        for (b, 0..) |cb, j| {
            const cost: usize = if (std.ascii.toLower(ca) == std.ascii.toLower(cb)) 0 else 1;
            cur[j + 1] = @min(@min(prev[j + 1] + 1, cur[j] + 1), prev[j] + cost);
        }
        @memcpy(prev[0 .. b.len + 1], cur[0 .. b.len + 1]);
    }
    return prev[b.len];
}

/// The closest of `names` to `input`, if it is near enough to be a typo
/// (fp16 → f16, q4_k_m → q4_k, conver → convert).
fn closestName(input: []const u8, names: []const []const u8) ?[]const u8 {
    var best: ?[]const u8 = null;
    var best_d: usize = 3;
    for (names) |name| {
        const d = editDistance(input, name);
        if (d < best_d) {
            best_d = d;
            best = name;
        }
    }
    return best;
}

/// A clap value parser for enum `E` that ignores case (Q4_K is q4_k; F16/f16
/// and BF16/bf16 are the same type under two spellings) and, for a name it does
/// not know, logs the nearest valid one and the full list.
fn choiceParser(
    comptime E: type,
    comptime what: []const u8,
    comptime shown: []const []const u8,
) fn ([]const u8) error{UnknownChoice}!E {
    return struct {
        fn parse(in: []const u8) error{UnknownChoice}!E {
            if (std.meta.stringToEnum(E, in)) |v| return v;
            inline for (@typeInfo(E).@"enum".field_names) |field_name| {
                if (std.ascii.eqlIgnoreCase(field_name, in)) return @field(E, field_name);
            }
            if (closestName(in, shown)) |near| {
                std.log.err("Unknown " ++ what ++ " '{s}'. Did you mean '{s}'?", .{ in, near });
            } else {
                std.log.err("Unknown " ++ what ++ " '{s}'.", .{in});
            }
            std.log.err("Choose one of: " ++ comptime joinComptime(shown, ", "), .{});
            return error.UnknownChoice;
        }
    }.parse;
}

/// Where `template` and `sensitivities` write: <dir>/<name>.json, where dir is
/// --output-dir (else the working directory) and name is --output-name (else
/// the command's default).
fn jsonOutPath(
    arena_alloc: std.mem.Allocator,
    output_dir: ?[]const u8,
    output_name: ?[]const u8,
    default_name: []const u8,
) ![]const u8 {
    const file_name = try arena_alloc.print("{s}.json", .{output_name orelse default_name});
    const dir = output_dir orelse return file_name;
    return std.Io.Dir.path.join(arena_alloc, &.{ dir, file_name });
}

/// Format a byte count into a human-readable string (binary units) in `buf`.
fn formatBytes(bytes: u64, buf: []u8) []const u8 {
    const units = [_][]const u8{ "B", "KiB", "MiB", "GiB", "TiB" };
    var value: f64 = @floatFromInt(bytes);
    var unit: usize = 0;
    while (value >= 1024.0 and unit < units.len - 1) : (unit += 1) value /= 1024.0;
    return std.mem.print(buf, "{d:.2} {s}", .{ value, units[unit] }) catch buf[0..0];
}

/// Refusals convert() and predictOutputSize() have already explained on their
/// way out, naming what is wrong and which flag gets past it. Leave here rather
/// than returning: a returned error prints a second, rawer copy of the message
/// plus a return trace, and a swallowed one tells a calling script the
/// conversion it did not do succeeded. Nothing has reached the stdout buffer on
/// these paths, so there is nothing to flush on the way out.
fn exitIfExplained(err: anyerror) void {
    switch (err) {
        error.UnknownArchitecture,
        error.UpscalingNotAllowed,
        error.UnknownPretokenizer,
        error.UnmappedTensors,
        error.HfNamesUnsupported,
        error.HfTokenizerUnreadable,
        error.SidecarExists,
        error.OutputWouldOverwriteSource,
        error.MissingArchitecture,
        error.MissingVocabulary,
        error.MissingDimensions,
        error.MissingMerges,
        error.InvalidArchOverride,
        error.IncompleteExperts,
        error.HfConfigUnsupported,
        error.HfConfigUnusable,
        error.MmprojMissing,
        error.MmprojUnusable,
        error.UnexpectedVisionShape,
        error.TargetCannotLoad,
        error.AttentionNeedsSafetensors,
        error.NoAttentionModules,
        => std.process.exit(1),
        else => {},
    }
}

/// Predict and print the final output size for a convert, without writing anything.
fn reportPredictedSize(
    f: anytype,
    opts: conv.ConvertOptions,
    allocator: std.mem.Allocator,
    arena_alloc: std.mem.Allocator,
    stdout: *std.Io.Writer,
) !void {
    const pred = conv.predictOutput(f, opts, allocator, arena_alloc) catch |err| {
        if (opts.target_issue.len > 0) std.log.warn("{s}", .{opts.target_issue});
        if (err == error.UnknownArchitecture) {
            std.log.err("Architecture not recognized. Pass --allow-unknown-arch (-u) to calculate size anyway. Results may be suboptimal.", .{});
        }
        // A refused convert predicts the size of a file it will not write.
        exitIfExplained(err);
        return err;
    };
    var buf: [32]u8 = undefined;
    try stdout.print("Estimated output size: {s} ({d} bytes)\n", .{ formatBytes(pred.size, &buf), pred.size });
    try stdout.print("Works with: {s}\n", .{try Target.worksWith(&pred.verdicts, arena_alloc)});
    const problem = try Target.problem(opts.target_issue, &pred.verdicts, opts.target, arena_alloc);
    if (problem.len > 0) {
        try stdout.print("{s}\n", .{problem});
        if (!opts.allow_incompatible) try stdout.print("convert will refuse it without --allow-incompatible\n", .{});
    }
    try stdout.flush();
}

/// Resolve the target against the opened file. Sizing plans past a refusal, so
/// it can report the size and the reason (`target_issue`) both.
fn resolveTarget(
    f: anytype,
    base: conv.ConvertOptions,
    for_size: bool,
    allocator: std.mem.Allocator,
    arena_alloc: std.mem.Allocator,
) conv.ConvertOptions {
    const opts = if (for_size) blk: {
        var allowed = base;
        allowed.allow_incompatible = true;
        var why: []const u8 = "";
        var opts = conv.planTarget(f, allowed, allocator, arena_alloc, &why) catch |err| targetFailed(err);
        opts.allow_incompatible = base.allow_incompatible;
        break :blk opts;
    } else conv.applyTarget(f, base, allocator, arena_alloc) catch |err| targetFailed(err);
    if (opts.target != .custom) {
        std.log.info("Target: {s}, writing {s}{s}", .{ opts.target.label(), @tagName(opts.filetype), if (opts.hf_names) " with HF tensor names" else "" });
    }
    conv.validateDatatypeForFiletype(opts.datatype, opts.filetype) catch std.process.exit(1);
    return opts;
}

fn targetFailed(err: anyerror) noreturn {
    exitIfExplained(err);
    std.log.err("resolving --target failed: {s}", .{@errorName(err)});
    std.process.exit(1);
}

/// Dump the tensor list as a JSON test fixture. With `with_shapes`, each entry
/// becomes {"name":…,"shape":[…]} — required by architectures that are only
/// separable by dimension (see `Arch.shape_detect` in ImageArch.zig).
fn dumpNames(
    tensors: []const types.Tensor,
    with_shapes: bool,
    allocator: std.mem.Allocator,
    stdout: *std.Io.Writer,
) !void {
    const json = if (with_shapes) blk: {
        const Entry = struct { name: []const u8, shape: []const usize };
        const entries = try allocator.alloc(Entry, tensors.len);
        defer allocator.free(entries);
        for (tensors, 0..) |t, i| entries[i] = .{ .name = t.name, .shape = t.dims };
        break :blk try std.json.Stringify.valueAlloc(allocator, entries, .{ .whitespace = .indent_1 });
    } else blk: {
        const names = try allocator.alloc([]const u8, tensors.len);
        defer allocator.free(names);
        for (tensors, 0..) |t, i| names[i] = t.name;
        break :blk try std.json.Stringify.valueAlloc(allocator, names, .{ .whitespace = .indent_2 });
    };
    defer allocator.free(json);
    try stdout.writeAll(json);
    try stdout.writeByte('\n');
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const start_ts = std.Io.Clock.Timestamp.now(io, .awake);
    const allocator = init.gpa;

    const params = comptime clap.parseParamsComptime(
        \\-h, --help                     Display this help and exit.
        \\-d, --datatype <DATATYPE>      When converting, the target datatype (default f16). Case does not matter; the list is at the end of --help.
        \\-T, --target <TARGET>          The program the output is for: comfyui, sdcpp, llamacpp, transformers, tensorpencil, or custom. Picks the file type (from -d) and tensor naming that program reads, and refuses output it cannot load. Default: comfyui for a diffusion model, llamacpp for an LLM, transformers for an image tokenizer; -f or -H without -T means custom. tensorpencil covers the Nemotron-Labs-Image models only.
        \\-f, --filetype <FILETYPE>      When converting, the target filetype: gguf (default), safetensors. Without -T, implies --target custom. GGUF from an HF checkpoint with a vision tower also writes the tower as mmproj-<output name>.gguf, as llama.cpp's converter would.
        \\-t, --template <FILENAME>      When converting, a ggufy JSON template, or a llama-quantize --tensor-type-file whose pattern=type rules override -d and sensitivities for the tensors they match.
        \\-o, --output-dir <DIR>         Output directory (default: same as source file).
        \\-n, --output-name <FILENAME>   Output filename without extension (default: source name + datatype).
        \\-j, --threads <INT>            Threads to use when quantizing. Defaults to number of cores.
        \\-a, --aggressiveness <INT>     How aggressively to quantize layers when using sensitivity. 100 is most aggressive, 1 is least.
        \\-x, --skip-sensitivity         Pass this to not use a built-in layer sensitivity file and just blindly quantize to target type.
        \\-s, --sensitivities <FILENAME> Path to a sensitivities JSON file to use (overrides built-in sensitivities) Sensitivities are only used for GGUF model output.
        \\-q, --use-quant-types <QTYPES> Quantization families to use with sensitivity (e.g. "k", "0,k", "0,1,k"). Default: match datatype.
        \\-m, --model-only               When output is safetensors, convert only the main model (UNet/transformer). Ignored for GGUF output.
        \\-H, --hf-names                 Keep HF state-dict names in the output. Safetensors output: write the HF LLM layout, HF names/shapes and RoPE-unpermuted Q/K from a llama-family GGUF, as model.safetensors unless -n says otherwise; a vision-language GGUF (qwen3vl, qwen2vl, qwen35) takes its vision tower from mmproj-<file name> beside it, or the one .gguf there whose name holds "mmproj" and the file's name. GGUF output: leave an LLM's HF names alone instead of renaming to llama.cpp's blk.*; the architecture is still written where ComfyUI-GGUF's text-encoder loader takes HF names under it (qwen3, qwen3vl, qwen2vl), so a single-file Qwen3-VL loads there with its vision tower. Without -T, implies --target custom.
        \\-I, --imatrix <FILENAME>       Importance matrix (llama.cpp imatrix GGUF) to steer the quantizer's scale search.
        \\-F, --force                    With --hf-names, overwrite existing HF sidecars (config.json, tokenizer.json, ...) instead of refusing.
        \\-u, --allow-unknown-arch       Allow converting files with unrecognized architectures, drop HF LLM tensors that have no llama.cpp name, and convert an LLM whose pre-tokenizer matches no llama.cpp tag (to GGUF: tagged "default", which llama.cpp tokenizes as gpt2; to an HF layout: without a tokenizer.json). Results may be suboptimal.
        \\    --attention <ATTENTION>    ComfyUI's per-block attention preference in a safetensors output: keep (default, whatever the source carries), int8 (comfy-kitchen int8 attention, as ComfyUI's own int8 bakes do; ignored on a GPU without the kernel), or default (none, leaving ComfyUI's choice). Independent of -d: the A in W8A8 or W4A8 covers linear layers, not attention. GGUF cannot carry it; use ComfyUI's Model Attention Backend node there.
        \\-W, --allow-incompatible       Write an output the --target program cannot load, with a warning, instead of refusing.
        \\-U, --allow-upscale            Allow converting from a lower-precision (quantized/FP8) source to a higher-precision target. The extra bits are fill-in; no quality is recovered.
        \\-A, --arch <NAME>              Set the architecture name written to the GGUF metadata (GGUF output only). Free-form, but not empty: for an LLM it also prefixes the <arch>.block_count/embedding_length/... keys llama.cpp looks up.
        \\-R, --stochastic-rounding <SEED> Seed for INT4_CONVROT_SR stochastic rounding. Omit for the built-in default seed; pass 0 to disable (deterministic, for comparison). Ignored by other types.
        \\-c, --calculate-size           With convert: compute and print the exact final output size without writing any file.
        \\-S, --shapes                   With names: emit {"name":…,"shape":[…]} objects instead of bare names, for architectures detected by shape.
        \\-v, --verbose                  Log every tensor as it is planned and written, instead of showing a progress bar.
        \\<COMMAND>    Specify a command: header, tree, metadata, convert, template, names, sensitivities, version
        \\<FILENAME>   The file to use for input (not required for the version command)
    );

    const parsers = comptime .{
        .DATATYPE = choiceParser(types.DataType, "datatype", &datatype_names),
        .FILETYPE = choiceParser(types.FileType, "filetype", &filetype_names),
        .TARGET = choiceParser(Target.Target, "target", &target_names),
        .ATTENTION = choiceParser(conv.AttentionMode, "attention mode", &attention_names),
        .COMMAND = choiceParser(Command, "command", &command_names),
        .FILENAME = clap.parsers.string,
        .DIR = clap.parsers.string,
        .INT = clap.parsers.int(usize, 10),
        .QTYPES = clap.parsers.string,
        .NAME = clap.parsers.string,
        .SEED = clap.parsers.int(u64, 10),
    };

    // Initialize our diagnostics, which can be used for reporting useful errors.
    // This is optional. You can also pass `.{}` to `clap.parse` if you don't
    // care about the extra information `Diagnostic` provides.
    var diag = clap.Diagnostic{};
    var res = clap.parse(clap.Help, &params, parsers, init.minimal.args, .{
        .diagnostic = &diag,
        .allocator = allocator,
    }) catch |err| {
        // choiceParser has already named the bad value and the valid ones.
        if (err != error.UnknownChoice) {
            diag.reportToFile(io, std.Io.File.stderr(), err) catch {};
            std.log.err("Run 'ggufy --help' for the commands and options.", .{});
        }
        std.process.exit(1);
    };
    defer res.deinit();
    verbose = res.args.verbose != 0;

    var stderr_buffer: [256]u8 = undefined;
    var err_writer = std.Io.File.stderr().writer(io, &stderr_buffer);
    const stderr = &err_writer.interface;
    _ = stderr;

    var stdout_buffer: [1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &stdout_buffer);
    const stdout = &stdout_writer.interface;

    if (res.args.help != 0) {
        try stdout.print("ggufy is a tool for LLM model files, particularly for converting between file types.\n\n", .{});
        try stdout.print("Usage: ggufy <COMMAND> <FILENAME> [options]\n\n", .{});
        try stdout.print("Possible commands:\n", .{});
        try stdout.print("  header         Shows header information for the specified file\n", .{});
        try stdout.print("  tree           Output tensor data in a tree format (SafeTensors only)\n", .{});
        try stdout.print("  metadata       Shows metadata information for the specified file\n", .{});
        try stdout.print("  convert        Convert the specified file into a different format or datatype\n", .{});
        try stdout.print("  template       Creates a json template from the specified file\n", .{});
        try stdout.print("  names          Dump tensor names as a JSON array (for test fixtures; -S to include shapes)\n", .{});
        try stdout.print("  sensitivities  Generate a sensitivities JSON template from the specified file\n", .{});
        try stdout.print("  version        Print version information\n\n", .{});
        try stdout.print("Options:\n", .{});
        try clap.help(stdout, clap.Help, &params, .{});
        try stdout.print("\nDatatypes (-d):\n", .{});
        try stdout.print("  GGUF:        " ++ comptime joinComptime(&gguf_types, " ") ++ "\n", .{});
        try stdout.print("               (iq2_xs, iq2_xxs and iq1_s need --imatrix)\n", .{});
        try stdout.print("  Safetensors: " ++ comptime joinComptime(&safetensors_types, " ") ++ "\n", .{});
        try stdout.print("\nExamples:\n", .{});
        try stdout.print("  ggufy convert model.safetensors -d q4_k\n", .{});
        try stdout.print("  ggufy convert model.safetensors -d q8_0 -c          (print the output size only)\n", .{});
        try stdout.print("  ggufy convert model.safetensors -d INT8_CONVROT -f safetensors\n", .{});
        try stdout.print("  ggufy header model.gguf\n", .{});
        try stdout.flush();
        return;
    }

    const command = res.positionals[0] orelse {
        std.log.err("No command given. Use --help to get more information.", .{});
        std.process.exit(1);
    };

    if (command == .version) {
        try stdout.print("ggufy {s}\n", .{build_options.version});
        try stdout.flush();
        return;
    }

    const path = res.positionals[1] orelse {
        std.log.err("No model file specified.", .{});
        std.process.exit(1);
    };
    const filetype = res.args.filetype orelse types.FileType.gguf;
    const datatype: ?types.DataType = res.args.datatype;
    const target: Target.Target = res.args.target orelse
        if (res.args.filetype != null or res.args.@"hf-names" != 0) .custom else .auto;
    // Refuse a target type the output container cannot hold before opening anything —
    // it used to be accepted and produce a file no reader could load. Any other
    // target picks the container from the type.
    if (target == .custom) conv.validateDatatypeForFiletype(datatype, filetype) catch std.process.exit(1);
    const template_path = res.args.template;
    const output_dir = res.args.@"output-dir";
    const output_name = res.args.@"output-name";
    // Zero threads used to crash the writer; an out-of-range aggressiveness was
    // silently clamped. Both are refused here, naming the accepted range.
    if (res.args.threads) |n| if (n == 0) {
        std.log.err("--threads must be at least 1 (omit it to use every core).", .{});
        std.process.exit(1);
    };
    if (res.args.aggressiveness) |a| if (a < 1 or a > 100) {
        std.log.err("--aggressiveness must be between 1 and 100, not {d}.", .{a});
        std.process.exit(1);
    };
    const threads = res.args.threads orelse @max(1, try std.Thread.getCpuCount());
    const skip_sensitivity = res.args.@"skip-sensitivity" != 0;
    const quantization_aggressiveness: f32 = @floatFromInt(res.args.aggressiveness orelse 50);
    const sensitivities_path = res.args.sensitivities;

    const model_only = res.args.@"model-only" != 0;
    const hf_names = res.args.@"hf-names" != 0;
    const force = res.args.force != 0;
    const allow_unknown_arch = res.args.@"allow-unknown-arch" != 0;
    const allow_upscale = res.args.@"allow-upscale" != 0;
    const arch_override = res.args.arch;
    const calculate_size = res.args.@"calculate-size" != 0;

    const allowed_quant_families: ?conv.QuantizationFamilies = if (res.args.@"use-quant-types") |s|
        conv.QuantizationFamilies.parse(s) catch {
            std.log.err("Invalid --use-quant-types value '{s}'. Use a comma-separated list of: 0, 1, k", .{s});
            std.process.exit(1);
        }
    else
        null;

    // Shared conversion options — used by both the real convert path and the
    // --calculate-size prediction, so the predicted size matches what convert writes.
    const convert_opts = conv.ConvertOptions{
        .io = io,
        .path = path,
        .filetype = filetype,
        .datatype = datatype,
        .template_path = template_path,
        .output_dir = output_dir,
        .output_name = output_name,
        .threads = threads,
        .skip_sensitivity = skip_sensitivity,
        .quantization_aggressiveness = quantization_aggressiveness,
        .sensitivities_path = sensitivities_path,
        .allowed_quant_families = allowed_quant_families,
        .model_only = model_only,
        .hf_names = hf_names,
        .force = force,
        .allow_unknown_arch = allow_unknown_arch,
        .allow_upscale = allow_upscale,
        .arch_override = arch_override,
        .imatrix_path = res.args.imatrix,
        .stochastic_rounding = res.args.@"stochastic-rounding",
        .target = target,
        .attention = res.args.attention orelse .keep,
        .filetype_requested = if (target == .custom) null else res.args.filetype,
        .allow_incompatible = res.args.@"allow-incompatible" != 0,
    };

    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch |err| {
        switch (err) {
            error.FileNotFound => std.log.err("{s}: no such file or folder.", .{path}),
            error.AccessDenied => std.log.err("{s}: permission denied.", .{path}),
            else => std.log.err("Cannot open {s}: {s}", .{ path, @errorName(err) }),
        }
        std.process.exit(1);
    };

    var read_buffer: [8]u8 = undefined;
    var reader = file.reader(io, &read_buffer);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const arena_alloc = arena.allocator();

    const file_type = types.FileType.detect_from_file(&reader.interface, allocator) catch types.FileType.safetensors;
    file.close(io);
    switch (file_type) {
        .safetensors => {
            var f = st.init(path, io, allocator, arena_alloc, false, false) catch |err| {
                switch (err) {
                    error.CorruptSafetensors => std.log.err("{s} is not a readable safetensors file: its header is missing, truncated or malformed.", .{path}),
                    error.ModelNotFound => std.log.err("{s} is a folder with no model in it. ggufy looks there for model.safetensors, diffusion_pytorch_model.safetensors, or the .index.json of a sharded one; pass the model file itself otherwise.", .{path}),
                    else => return err,
                }
                std.process.exit(1);
            };
            defer f.deinit();

            switch (command) {
                .header => {
                    try f.printHeader(stdout);
                },
                .tree => {
                    try f.printTensorTree(stdout);
                },
                .metadata => {
                    try f.printMetadata(stdout);
                },
                .convert => {
                    const opts = resolveTarget(&f, convert_opts, calculate_size, allocator, arena_alloc);
                    if (calculate_size) {
                        try reportPredictedSize(&f, opts, allocator, arena_alloc, stdout);
                    } else try runConvert(&f, opts, io, allocator, arena_alloc);
                },
                .template => {
                    const out_path = try jsonOutPath(arena_alloc, output_dir, output_name, "template");
                    const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
                    defer out_file.close(io);
                    var writer_buffer: [8192]u8 = undefined;
                    var out_writer = out_file.writer(io, &writer_buffer);
                    var writer = &out_writer.interface;
                    const arch_ptr = try imagearch.detectArchFromTensors(f.tensors.items, allocator);
                    try conv.writeTemplateFromFile(
                        &f,
                        arch_ptr,
                        true, // reverse dims: safetensors → GGUF template convention
                        writer,
                        allocator,
                        arena_alloc,
                    );
                    try writer.flush();
                    std.log.info("Template exported to {s}", .{out_path});
                },
                .sensitivities => {
                    const out_path = try jsonOutPath(arena_alloc, output_dir, output_name, "sensitivities");
                    const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
                    defer out_file.close(io);
                    var writer_buffer: [8192]u8 = undefined;
                    var out_writer = out_file.writer(io, &writer_buffer);
                    var writer = &out_writer.interface;
                    const arch_ptr = try imagearch.detectArchFromTensors(f.tensors.items, allocator);
                    const threshold: u64 = if (arch_ptr) |a| (a.threshhold orelse conv.QUANTIZATION_THRESHOLD) else conv.QUANTIZATION_THRESHOLD;
                    try conv.generateSensitivitiesFromTensors(
                        f.tensors.items,
                        arch_ptr,
                        threshold,
                        writer,
                        arena_alloc,
                    );
                    try writer.flush();
                    std.log.info("Sensitivities exported to {s}", .{out_path});
                },
                .names => try dumpNames(f.tensors.items, res.args.shapes != 0, allocator, stdout),
                .version => unreachable,
            }
        },
        .gguf => {
            var f = gguf.init(path, io, allocator, arena_alloc, false) catch |err| switch (err) {
                error.EndOfStream, error.CorruptGguf, error.InvalidGgmlType => {
                    std.log.err("{s} is not a readable GGUF file ({s}): it is truncated or malformed.", .{ path, @errorName(err) });
                    std.process.exit(1);
                },
                else => return err,
            };
            defer f.deinit();

            std.log.info("GGUF format version {}", .{f.version});
            switch (command) {
                .header => {
                    try f.readGgufTensorHeader();
                },
                .tree => {
                    std.log.err("tree works on safetensors files only; use 'ggufy header' to list a GGUF's tensors.", .{});
                    std.process.exit(1);
                },
                .metadata => {
                    try f.readGgufMetadata(stdout);
                },
                .convert => {
                    const opts = resolveTarget(&f, convert_opts, calculate_size, allocator, arena_alloc);
                    if (calculate_size) {
                        try reportPredictedSize(&f, opts, allocator, arena_alloc, stdout);
                    } else try runConvert(&f, opts, io, allocator, arena_alloc);
                },
                .names => try dumpNames(f.tensors.items, res.args.shapes != 0, allocator, stdout),
                .template => {
                    const out_path = try jsonOutPath(arena_alloc, output_dir, output_name, "template");
                    const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
                    defer out_file.close(io);
                    var writer_buffer: [8192]u8 = undefined;
                    var out_writer = out_file.writer(io, &writer_buffer);
                    var writer = &out_writer.interface;
                    try f.writeTemplate(writer);
                    try writer.flush();
                    std.log.info("Template exported to {s}", .{out_path});
                },
                .sensitivities => {
                    const out_path = try jsonOutPath(arena_alloc, output_dir, output_name, "sensitivities");
                    const out_file = try std.Io.Dir.cwd().createFile(io, out_path, .{ .truncate = true });
                    defer out_file.close(io);
                    var writer_buffer: [8192]u8 = undefined;
                    var out_writer = out_file.writer(io, &writer_buffer);
                    var writer = &out_writer.interface;
                    const arch_ptr = try imagearch.detectArchFromTensors(f.tensors.items, allocator);
                    const threshold: u64 = if (arch_ptr) |a| (a.threshhold orelse conv.QUANTIZATION_THRESHOLD) else conv.QUANTIZATION_THRESHOLD;
                    try conv.generateSensitivitiesFromTensors(
                        f.tensors.items,
                        arch_ptr,
                        threshold,
                        writer,
                        arena_alloc,
                    );
                    try writer.flush();
                    std.log.info("Sensitivities exported to {s}", .{out_path});
                },
                .version => unreachable,
            }
        },
    }
    try stdout.flush();
    std.log.debug("Total bytes used in arena allocator: {}", .{arena.queryCapacity()});
    const elapsed = start_ts.durationTo(std.Io.Clock.Timestamp.now(io, .awake));
    std.log.info("Completed in {d:.2} seconds.", .{@as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / std.time.ns_per_s});
}

test "editDistance ignores case and counts edits" {
    try std.testing.expectEqual(@as(usize, 0), editDistance("Q4_K", "q4_k"));
    try std.testing.expectEqual(@as(usize, 1), editDistance("fp16", "f16"));
    try std.testing.expectEqual(@as(usize, 2), editDistance("q4_k_m", "q4_k"));
    try std.testing.expectEqual(@as(usize, 3), editDistance("", "abc"));
}

test "closestName suggests near typos only" {
    try std.testing.expectEqualStrings("convert", closestName("conver", &command_names).?);
    try std.testing.expectEqualStrings("f16", closestName("fp16", &datatype_names).?);
    try std.testing.expectEqualStrings("q4_k", closestName("q4_k_m", &datatype_names).?);
    try std.testing.expectEqualStrings("comfyui", closestName("comfy", &target_names).?);
    try std.testing.expect(closestName("banana", &command_names) == null);
}

test "choiceParser takes any case of a known name" {
    const parse = choiceParser(types.DataType, "datatype", &datatype_names);
    try std.testing.expectEqual(types.DataType.q4_k, try parse("q4_k"));
    try std.testing.expectEqual(types.DataType.q4_k, try parse("Q4_K"));
    try std.testing.expectEqual(types.DataType.INT8_CONVROT, try parse("int8_convrot"));
    try std.testing.expectEqual(types.DataType.F16, try parse("F16"));
    try std.testing.expectEqual(types.DataType.f16, try parse("f16"));
    const cmd = choiceParser(Command, "command", &command_names);
    try std.testing.expectEqual(Command.convert, try cmd("Convert"));
}

test "every listed datatype parses" {
    for (datatype_names) |name| _ = std.meta.stringToEnum(types.DataType, name) orelse return error.TestUnexpectedResult;
    for (command_names) |name| _ = std.meta.stringToEnum(Command, name) orelse return error.TestUnexpectedResult;
    for (target_names) |name| _ = std.meta.stringToEnum(Target.Target, name) orelse return error.TestUnexpectedResult;
    for (attention_names) |name| _ = std.meta.stringToEnum(conv.AttentionMode, name) orelse return error.TestUnexpectedResult;
}

test "jsonOutPath honours --output-dir and --output-name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("template.json", try jsonOutPath(a, null, null, "template"));
    try std.testing.expectEqualStrings("mine.json", try jsonOutPath(a, null, "mine", "template"));
    try std.testing.expectEqualStrings("out/mine.json", try jsonOutPath(a, "out", "mine", "template"));
}
