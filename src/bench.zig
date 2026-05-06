const std = @import("std");
const Io = std.Io;
const compile_mod = @import("compile.zig");
const grad = @import("grad.zig");
const simplify = @import("simplify.zig").simplify;
const tree = @import("tree.zig");

const iterations = 20_000_000;
const warmup_runs = 2;
const measured_runs = 10;

const BenchResult = struct {
    elapsed: u64,
    checksum: f64,
};

const BenchCase = struct {
    name: []const u8,
    f: *const fn ([]const f64) callconv(.@"inline") f64,
};

const polynomial_expr = tree.add(
    &tree.pow(&tree.x(0), &tree.c(2.0)),
    &tree.mul(&tree.x(0), &tree.x(1)),
);
const polynomial_dx_expr = grad.diff(&polynomial_expr, 0);
const polynomial_dx_simplified_expr = simplify(polynomial_dx_expr);
const polynomial = compile_mod.compile(&polynomial_expr);
const polynomial_dx = compile_mod.compile(polynomial_dx_expr);
const polynomial_dx_simplified = compile_mod.compile(polynomial_dx_simplified_expr);

const sigmoid_expr = tree.div(
    &tree.c(1.0),
    &tree.add(&tree.c(1.0), &tree.exp(&tree.neg(&tree.x(0)))),
);
const sigmoid_dx_expr = grad.diff(&sigmoid_expr, 0);
const sigmoid_dx_simplified_expr = simplify(sigmoid_dx_expr);
const sigmoid = compile_mod.compile(&sigmoid_expr);
const sigmoid_dx = compile_mod.compile(sigmoid_dx_expr);
const sigmoid_dx_simplified = compile_mod.compile(sigmoid_dx_simplified_expr);

inline fn handwrittenPolynomial(params: []const f64) f64 {
    return params[0] * params[0] + params[0] * params[1];
}

inline fn handwrittenPolynomialDx(params: []const f64) f64 {
    return 2.0 * params[0] + params[1];
}

inline fn handwrittenSigmoid(params: []const f64) f64 {
    return 1.0 / (1.0 + @exp(-params[0]));
}

inline fn handwrittenSigmoidDx(params: []const f64) f64 {
    const y = handwrittenSigmoid(params);
    return y * (1.0 - y);
}

fn now(io: Io) i96 {
    return Io.Clock.awake.now(io).nanoseconds;
}

fn runOnce(io: Io, comptime f: fn ([]const f64) callconv(.@"inline") f64) BenchResult {
    var params = [_]f64{ 7.0, 5.0 };
    var acc: f64 = 0.0;

    const start = now(io);
    for (0..iterations) |i| {
        params[0] = 1.0 + @as(f64, @floatFromInt(i % 17));
        params[1] = 2.0 + @as(f64, @floatFromInt(i % 13));
        acc += f(&params);
    }
    const elapsed: u64 = @intCast(now(io) - start);

    std.mem.doNotOptimizeAway(acc);
    return .{ .elapsed = elapsed, .checksum = acc };
}

fn bestResult(a: BenchResult, b: BenchResult) BenchResult {
    return if (a.elapsed <= b.elapsed) a else b;
}

fn bench(io: Io, comptime name: []const u8, comptime f: fn ([]const f64) callconv(.@"inline") f64) BenchResult {
    for (0..warmup_runs) |_| {
        _ = runOnce(io, f);
    }

    var best = BenchResult{ .elapsed = std.math.maxInt(u64), .checksum = 0.0 };
    for (0..measured_runs) |_| {
        best = bestResult(best, runOnce(io, f));
    }

    report(name, best);
    return best;
}

fn report(comptime name: []const u8, result: BenchResult) void {
    std.debug.print("{s}: {d} ns total, {d:.3} ns/call, checksum={d:.6}\n", .{
        name,
        result.elapsed,
        @as(f64, @floatFromInt(result.elapsed)) / @as(f64, @floatFromInt(iterations)),
        result.checksum,
    });
}

fn ratio(comptime lhs_name: []const u8, lhs: BenchResult, comptime rhs_name: []const u8, rhs: BenchResult) void {
    std.debug.print("{s} / {s}: {d:.3}x\n", .{
        lhs_name,
        rhs_name,
        @as(f64, @floatFromInt(lhs.elapsed)) / @as(f64, @floatFromInt(rhs.elapsed)),
    });
}

pub fn main(init: std.process.Init) void {
    const io = init.io;

    std.debug.print("iterations: {d}\n", .{iterations});
    std.debug.print("warmup runs: {d}, measured runs: {d}\n\n", .{ warmup_runs, measured_runs });

    std.debug.print("polynomial: x0^2 + x0*x1\n", .{});
    const poly_compiled = bench(io, "compiled polynomial", polynomial);
    const poly_handwritten = bench(io, "handwritten polynomial", handwrittenPolynomial);
    const poly_dx = bench(io, "compiled polynomial dx", polynomial_dx);
    const poly_dx_simplified = bench(io, "simplified polynomial dx", polynomial_dx_simplified);
    const poly_dx_handwritten = bench(io, "handwritten polynomial dx", handwrittenPolynomialDx);
    ratio("compiled polynomial", poly_compiled, "handwritten polynomial", poly_handwritten);
    ratio("compiled polynomial dx", poly_dx, "handwritten polynomial dx", poly_dx_handwritten);
    ratio("simplified polynomial dx", poly_dx_simplified, "handwritten polynomial dx", poly_dx_handwritten);

    std.debug.print("\nsigmoid: 1 / (1 + exp(-x))\n", .{});
    const sig_compiled = bench(io, "compiled sigmoid", sigmoid);
    const sig_handwritten = bench(io, "handwritten sigmoid", handwrittenSigmoid);
    const sig_dx = bench(io, "compiled sigmoid dx", sigmoid_dx);
    const sig_dx_simplified = bench(io, "simplified sigmoid dx", sigmoid_dx_simplified);
    const sig_dx_handwritten = bench(io, "handwritten sigmoid dx", handwrittenSigmoidDx);
    ratio("compiled sigmoid", sig_compiled, "handwritten sigmoid", sig_handwritten);
    ratio("compiled sigmoid dx", sig_dx, "handwritten sigmoid dx", sig_dx_handwritten);
    ratio("simplified sigmoid dx", sig_dx_simplified, "handwritten sigmoid dx", sig_dx_handwritten);
}
